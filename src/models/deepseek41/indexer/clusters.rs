// Adapted from AttentionIndex https://arxiv.org/abs/2611.02508
// Causal inverted lists over eight-key blocks. Use the native candidate
// layer's winners as probes rather than projecting every upper query twice.
use super::{BLOCK, BLOCKS, COMPACT_AFTER, Selection, WIDTH};

const BINS: usize = 64;
pub(super) const PROBES: usize = BLOCKS / 2;
pub(super) struct Lists {
    // A six-bit signed projection per key is sufficient to rebuild the last
    // block after a speculative rollback. Posting lists contain full blocks.
    codes: Vec<u8>,
    labels: Vec<usize>,
    lists: [Vec<u32>; BINS],
}
fn signature(key: &[f32]) -> u8 {
    let mut bits = 0;
    for bit in 0..6 {
        let mut sum = 0.;
        for (j, &x) in key.iter().enumerate() {
            sum += if (j & (1 << bit)) == 0 { x } else { -x };
        }
        bits |= u8::from(sum > 0.) << bit;
    }
    bits
}
impl Lists {
    pub(super) fn new() -> Self {
        Self {
            codes: Vec::new(),
            labels: Vec::new(),
            lists: std::array::from_fn(|_| Vec::new()),
        }
    }
    pub(super) fn store(&mut self, start: usize, keys: &[f32]) {
        self.codes.truncate(start);
        // A missing prefix must not be substituted with fabricated keys.
        if self.codes.len() != start {
            return;
        }
        while self.labels.len() > start / BLOCK {
            let label = self.labels.pop().unwrap();
            self.lists[label].pop();
        }
        for key in keys.chunks_exact(WIDTH) {
            self.codes.push(signature(key));
            if self.codes.len().is_multiple_of(BLOCK) {
                let window = &self.codes[self.codes.len() - BLOCK..];
                let mut label = 0;
                for bit in 0..6 {
                    let ones = window.iter().filter(|&&v| v & (1 << bit) != 0).count();
                    label |= usize::from(ones > BLOCK / 2) << bit;
                }
                self.lists[label].push(self.labels.len() as u32);
                self.labels.push(label);
            }
        }
    }
    pub(super) fn refine(&self, visible: usize, s: &mut Selection) {
        if visible <= COMPACT_AFTER || visible > self.codes.len() {
            return;
        }
        let complete = visible / BLOCK;
        let last = (visible - 1) / BLOCK;
        let mut votes = [0u32; BINS];
        s.candidates.clear();
        s.candidates.resize(last + 1, false);
        s.candidates[last] = true;
        let mut left = PROBES - 1;
        for &r in &s.rows {
            let id = r as usize / BLOCK;
            if id < complete {
                votes[self.labels[id]] += 1;
            }
            if !std::mem::replace(&mut s.candidates[id], true) {
                left -= 1;
            }
        }
        let mut order: [usize; BINS] = std::array::from_fn(|i| i);
        order.sort_unstable_by_key(|&i| (std::cmp::Reverse(votes[i]), i));
        'bins: for i in order {
            let list = &self.lists[i];
            let end = list.partition_point(|&b| (b as usize) < complete);
            for &b in list[..end].iter().rev() {
                if !std::mem::replace(&mut s.candidates[b as usize], true) {
                    left -= 1;
                    if left == 0 {
                        break 'bins;
                    }
                }
            }
        }
        s.blocks.clear();
        s.blocks.extend(
            s.candidates
                .iter()
                .enumerate()
                .filter_map(|(i, &b)| b.then_some(i as u32)),
        );
        debug_assert_eq!(s.blocks.len(), PROBES);
    }
}
#[test]
fn partial_blocks_and_rewrites_never_leak_future_labels() {
    let n = COMPACT_AFTER + 11;
    let keys = (0..(n + 100) * WIDTH)
        .map(|i| ((i * 79 + i / 99) % 157) as f32 - 78.)
        .collect::<Vec<_>>();
    let mut l = Lists::new();
    l.store(0, &keys[..n * WIDTH]);
    let select = |lists: &Lists| {
        let mut s = Selection {
            rows: (0..512).map(|i| i * 17).collect(),
            ..Default::default()
        };
        lists.refine(n, &mut s);
        assert_eq!(s.blocks.len(), PROBES);
        assert_eq!(*s.blocks.last().unwrap() as usize, (n - 1) / BLOCK);
        assert!(s.rows.iter().all(|&id| s.candidates[id as usize / BLOCK]));
        s.blocks
    };
    let original = select(&l);
    l.store(n, &keys[n * WIDTH..]);
    assert_eq!(select(&l), original);
    l.store(n - 99, &keys[(n - 99) * WIDTH..n * WIDTH]);
    assert_eq!(select(&l), original);
    l.store(0, &keys[..WIDTH]);
    assert!(l.lists.iter().all(Vec::is_empty));
}
