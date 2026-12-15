//! Share table projections within one long prefill layer. The residual gate
//! remains position-specific, and decode uses its own projection cache.
use super::residual::ENGRAM_BATCH as BATCH;
use super::{DIM, ENGRAM_ROWS, STREAMS};
use std::collections::HashMap;

type Key = [u64; ENGRAM_ROWS];
pub(super) const PROJECTED: usize = (STREAMS + 1) * DIM;
pub(super) const MIN_ROWS: usize = 2048;

pub(super) fn reserve(available: usize) -> Vec<f32> {
    let mut values = Vec::new();
    for rows in [512, 256, 128, 64] {
        let len = rows * PROJECTED;
        if len * size_of::<f32>() <= available / 64 && values.try_reserve_exact(len).is_ok() {
            values.resize(len, 0.);
            break;
        }
    }
    values
}

// Count distinct batches, since repeats within one batch already share work.
pub(super) fn frequent(mut keys: impl Iterator<Item = Key>, capacity: usize) -> Vec<Key> {
    let mut counts = HashMap::new();
    let mut unique = Vec::with_capacity(BATCH);
    let mut seen = std::collections::HashSet::with_capacity(BATCH);
    loop {
        unique.clear();
        seen.clear();
        unique.extend(keys.by_ref().take(BATCH).filter(|key| seen.insert(*key)));
        if unique.is_empty() {
            break;
        }
        for &key in &unique[..shareable(unique.len())] {
            *counts.entry(key).or_insert(0usize) += 1;
        }
    }
    let mut ranked: Vec<_> = counts
        .into_iter()
        .filter_map(|(key, n)| (n >= 3).then_some((n, key)))
        .collect();
    ranked.sort_unstable_by(|a, b| b.cmp(a));
    // Avoid an extra launch for a handful of repetitions.
    ranked.truncate(ranked.len().min(capacity) / 16 * 16);
    ranked.into_iter().map(|(_, key)| key).collect()
}

fn shareable(n: usize) -> usize {
    let padded = n.next_multiple_of(8);
    if padded.is_multiple_of(16) {
        n
    } else {
        padded / 32 * 32
    }
}

// Only WMMA rows may use the shared projections. A final 8- or 24-row
// launch uses a different reduction, so leave it intact after compaction.
pub(super) fn compact(
    keys: &mut Vec<Key>,
    indices: &mut [usize],
    hot: &HashMap<Key, usize>,
) -> usize {
    let n = keys.len();
    let split = shareable(n);
    let mut remap = [0; BATCH];
    let mut used = 0;
    for i in 0..split {
        if let Some(&slot) = hot.get(&keys[i]) {
            remap[i] = BATCH + slot;
        } else {
            keys[used] = keys[i];
            remap[i] = used;
            used += 1;
        }
    }
    let hits = split - used;
    let aligned = used.next_multiple_of(if split == n { 16 } else { 32 });
    if split < n {
        keys.copy_within(split..n, aligned);
    }
    for index in indices {
        *index = if *index < split {
            remap[*index]
        } else {
            aligned + (*index - split)
        };
    }
    keys.resize((aligned + n - split).next_multiple_of(8), keys[0]);
    hits
}

#[test]
fn compact_keeps_projection_kind_and_key() {
    for n in 1..=BATCH {
        let original: Vec<_> = (0..n).map(|i| [i as u64; ENGRAM_ROWS]).collect();
        for period in [1, 2, 7, 32] {
            let mut keys = original.clone();
            let hot = keys
                .iter()
                .step_by(period)
                .copied()
                .enumerate()
                .map(|(i, k)| (k, i))
                .collect();
            let mut indices = (0..n).rev().chain(0..n).collect::<Vec<_>>();
            let before = indices.clone();
            compact(&mut keys, &mut indices, &hot);
            let scalar = |i: usize, len: usize| !len.is_multiple_of(16) && i >= len / 32 * 32;
            assert!(keys.len() <= n.next_multiple_of(8));
            for (i, j) in before.into_iter().zip(indices) {
                let was_scalar = scalar(i, n.next_multiple_of(8));
                if j >= BATCH {
                    assert!(!was_scalar);
                    assert_eq!(hot[&original[i]], j - BATCH);
                } else {
                    assert_eq!(original[i], keys[j]);
                    assert_eq!(was_scalar, scalar(j, keys.len()));
                }
            }
        }
    }
}

#[test]
fn repeated_batches_exclude_scalar_tail_and_respect_capacity() {
    let rows = (0..BATCH)
        .map(|i| [i.min(39) as u64; ENGRAM_ROWS])
        .collect::<Vec<_>>();
    let repeat = |n| rows.iter().copied().cycle().take(BATCH * n);
    assert!(frequent(repeat(2), 512).is_empty());
    assert!(frequent(repeat(3), 0).is_empty());
    assert_eq!(frequent(repeat(3), 16).len(), 16);
    let hot = frequent(repeat(3), 512);
    assert_eq!(hot.len(), 32);
    assert!(hot.iter().all(|key| key[0] < 32));
    assert!(reserve(0).is_empty());
}
