//! Keep the live stream state and two earlier checkpoints. Only the local rings wrap.
//! Compressed keys and values stay at their original absolute positions.
use super::{DeepSeek41, SLIDING_WINDOW};
use std::io;

pub(super) struct Prefix {
    latest: Snapshot,
    earlier: Option<Snapshot>,
    system: Option<Snapshot>,
    boundary: usize,
}

struct Snapshot {
    len: usize,
    lower_only: bool,
    previous_window: bool,
    local: Vec<u8>,
    features: Vec<f32>,
}

fn system_boundary(prompt: &[u32], user_token: Option<u32>) -> usize {
    user_token
        .and_then(|id| prompt.iter().position(|&t| t == id))
        .unwrap_or(0)
        / SLIDING_WINDOW
        * SLIDING_WINDOW
}

fn extends_history(history: &[u32], prompt: &[u32]) -> bool {
    !history.is_empty() && history.len() < prompt.len() && prompt.starts_with(history)
}

// Live state can end inside a prefill chunk. Work backwards from the original
// boundary to preserve checkpoint alignment and leave a nonempty final chunk.
pub(super) fn prefill_parts(
    prompt: &[u32],
    reused: usize,
    capacity: usize,
) -> (impl Iterator<Item = &[u32]> + Clone, &[u32]) {
    // A wide MoE batch should not force a long tail on the next request.
    let stride = capacity.min(SLIDING_WINDOW);
    let last = (prompt.len() - 1) / stride * stride;
    // The KV ring retains two complete windows plus a partial tail. When the
    // starting position is aligned, keep the tail in the last wide pass
    // instead of loading every layer again just to save checkpoints.
    let wide = capacity >= 512
        && capacity.is_multiple_of(SLIDING_WINDOW)
        && reused.is_multiple_of(SLIDING_WINDOW);
    let split_at = if wide {
        reused + (prompt.len() - reused - 1) / capacity * capacity
    } else {
        last.max(reused)
    };
    let (before, tail) = prompt.split_at(split_at);
    let split = if !wide && capacity > stride && before.len() - reused > capacity {
        last.saturating_sub(stride).max(reused)
    } else {
        before.len()
    };
    let (bulk, suffix) = before.split_at(split);
    (
        bulk[reused..]
            .rchunks(capacity)
            .rev()
            .chain(suffix.chunks(capacity)),
        tail,
    )
}

// A lower-only snapshot is never a live decode state. Check the actual
// first batch after the edit, including the unaligned and short-tail cases.
fn can_resume_lower(
    len: usize,
    boundary: usize,
    prompt: &[u32],
    capacity: usize,
    rebuilds_upper: impl FnOnce(usize) -> bool,
) -> bool {
    if boundary > len || len >= prompt.len() {
        return false;
    }
    let (mut chunks, tail) = prefill_parts(prompt, len, capacity);
    rebuilds_upper(chunks.next().unwrap_or(tail).len())
}

fn should_save(len: usize, saved: usize, prompt: usize, capacity: usize) -> bool {
    // Only complete compression groups are safe to roll back to.
    len > saved
        && len.is_multiple_of(2)
        && (saved == 0 || len - saved >= 512 || prompt - len <= capacity + SLIDING_WINDOW)
}

impl Snapshot {
    pub(super) fn reserve(engine: &DeepSeek41<'_>) -> Option<Self> {
        let mut local = Vec::new();
        let mut features = Vec::new();
        let size = engine.gpu.local_attention_bytes();
        let count = engine
            .dspark_capture
            .as_ref()
            .map_or(0, |c| c.features.len());
        local.try_reserve_exact(size).ok()?;
        features.try_reserve_exact(count).ok()?;
        local.resize(size, 0);
        features.resize(count, 0.);
        Some(Self {
            len: 0,
            lower_only: false,
            previous_window: false,
            local,
            features,
        })
    }

    fn copy_from(&mut self, other: &Self) {
        self.local.copy_from_slice(&other.local);
        self.features.copy_from_slice(&other.features);
        self.len = other.len;
        self.lower_only = other.lower_only;
        self.previous_window = other.previous_window;
    }

    // One download holds both windows. Once rolled back, the older boundary
    // cannot be moved back again without a new snapshot.
    fn matched_len(&self, history: &[u32], prompt: &[u32]) -> usize {
        if self.matches(history, prompt) {
            return self.len;
        }
        if self.previous_window && self.len > SLIDING_WINDOW {
            let len = self.len - SLIDING_WINDOW;
            if len < prompt.len() && history.get(..len) == prompt.get(..len) {
                return len;
            }
        }
        0
    }

    fn truncate(&mut self, len: usize) {
        if self.len != len {
            self.previous_window = false;
            self.len = len;
        }
    }

    fn matches(&self, history: &[u32], prompt: &[u32]) -> bool {
        self.len > 0 && self.len < prompt.len() && history.get(..self.len) == prompt.get(..self.len)
    }
}

impl Prefix {
    pub(super) fn reserve(engine: &DeepSeek41<'_>, server: bool) -> Option<Self> {
        Some(Self {
            latest: Snapshot::reserve(engine)?,
            earlier: Snapshot::reserve(engine),
            system: if server {
                Snapshot::reserve(engine)
            } else {
                None
            },
            boundary: 0,
        })
    }

    // Split only on a cold request whose final checkpoint would overshoot
    // the system prefix. A short user turn already fits in the local ring.
    pub(super) fn split(&self, reused: usize, n: usize) -> usize {
        if self.boundary > reused && n - self.boundary > SLIDING_WINDOW {
            self.boundary
        } else {
            reused
        }
    }

    pub(super) fn restore(
        &mut self,
        engine: &mut DeepSeek41<'_>,
        prompt: &[u32],
        has_images: bool,
        user_token: Option<u32>,
        capacity: usize,
    ) -> io::Result<()> {
        self.boundary = 0;
        if let Some(system) = &mut self.system {
            if !has_images && engine.images.is_empty() && system.matches(&engine.history, prompt) {
                self.boundary = system.len;
            } else {
                system.len = 0;
                if !has_images {
                    self.boundary = system_boundary(prompt, user_token);
                }
            }
        }
        // Committed tokens include the previous reply up to the last evaluated
        // position. The KV rings, half-groups and draft features are still live.
        if !has_images && engine.images.is_empty() && extends_history(&engine.history, prompt) {
            engine.verification_output_pairs = 0;
            return Ok(());
        }
        if !has_images && engine.images.is_empty() {
            let history = &engine.history;
            let matched = |s: &Snapshot| {
                let len = s.matched_len(history, prompt);
                if len > 0
                    && s.lower_only
                    && !can_resume_lower(len, self.boundary, prompt, capacity, |n| {
                        engine.rebuilds_upper(n)
                    })
                {
                    return 0;
                }
                len
            };
            let latest = matched(&self.latest);
            let earlier = self.earlier.as_ref().map_or(0, matched);
            if let Some(system) = &self.system
                && system.len > latest.max(earlier)
            {
                self.latest.copy_from(system);
                if let Some(earlier) = &mut self.earlier {
                    earlier.truncate(0);
                }
                return self.load_latest(engine);
            }
            if earlier > latest
                && let Some(old) = &mut self.earlier
            {
                std::mem::swap(&mut self.latest, old);
                old.truncate(0);
            }
            if latest.max(earlier) > 0 {
                self.latest.truncate(latest.max(earlier));
                if let Some(old) = &mut self.earlier
                    && old.len > self.latest.len
                {
                    old.truncate(0);
                }
                return self.load_latest(engine);
            }
        }
        self.latest.truncate(0);
        if let Some(earlier) = &mut self.earlier {
            earlier.truncate(0);
        }
        engine.reset_sequence();
        Ok(())
    }

    // Cancellation may interrupt any layer. Discard the partial chunk and
    // restore only a fully committed prefix, including the DSpark ring.
    pub(super) fn rollback(&mut self, engine: &mut DeepSeek41<'_>) -> io::Result<()> {
        self.discard_incomplete();
        self.load_latest(engine)
    }

    fn discard_incomplete(&mut self) {
        if self.latest.lower_only {
            self.latest.truncate(0);
            if let Some(previous) = &mut self.earlier
                && !previous.lower_only
            {
                std::mem::swap(&mut self.latest, previous);
            }
        }
    }

    fn load_latest(&self, engine: &mut DeepSeek41<'_>) -> io::Result<()> {
        if self.latest.len == 0 {
            engine.reset_sequence();
            return Ok(());
        }
        engine.gpu.restore_local_attention(&self.latest.local)?;
        if let Some(capture) = &mut engine.dspark_capture {
            capture.features.copy_from_slice(&self.latest.features);
        }
        engine.history.truncate(self.latest.len);
        engine.verification_output_pairs = 0;
        for (layer, state) in engine.attention.iter_mut().enumerate() {
            state.pending = None;
            if let Some(count) = self.latest.len.checked_div(engine.ratios[layer] as usize) {
                state.compressed.truncate(count);
            }
        }
        Ok(())
    }

    pub(super) fn save(
        &mut self,
        engine: &mut DeepSeek41<'_>,
        prompt: usize,
        capacity: usize,
        lower_only: bool,
    ) -> io::Result<()> {
        // A combined pass has already evaluated the tail. Capture the
        // same complete groups as if we had stopped before that tail.
        let len = if engine.history.len() == prompt {
            (prompt - 1) / SLIDING_WINDOW * SLIDING_WINDOW
        } else {
            engine.history.len()
        };
        if (!should_save(len, self.latest.len, prompt, capacity)
            && !(len > self.latest.len && len == self.boundary))
            || !engine.images.is_empty()
        {
            return Ok(());
        }
        if let Some(earlier) = &mut self.earlier {
            std::mem::swap(&mut self.latest, earlier);
        }
        engine.gpu.save_local_attention(&mut self.latest.local)?;
        if let Some(capture) = &engine.dspark_capture {
            self.latest.features.copy_from_slice(&capture.features);
        }
        // The 384-row rings retain two windows before len and a partial
        // tail. Keep the preceding batch in earlier for longer edits instead
        // of overwriting it with a duplicate of the final rings.
        debug_assert!(!lower_only || len != self.boundary);
        self.latest.lower_only = lower_only;
        self.latest.previous_window = !lower_only
            && capacity > SLIDING_WINDOW
            && len > SLIDING_WINDOW
            && prompt - len <= SLIDING_WINDOW;
        self.latest.len = len;
        if self.boundary == len
            && let Some(system) = &mut self.system
        {
            system.copy_from(&self.latest);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn system_snapshot_requires_identical_tokens_before_user() {
        let mut a = vec![7; 399];
        a[280] = 9;
        let mut b = a.clone();
        b[281] = 3;
        let s = Snapshot {
            len: system_boundary(&a, Some(9)),
            lower_only: false,
            previous_window: false,
            local: vec![],
            features: vec![],
        };
        assert_eq!(s.len, 256);
        assert!(s.matches(&a, &b));
        b[17] = 4;
        assert!(!s.matches(&a, &b));
        assert_eq!(system_boundary(&a, None), 0);
    }

    #[test]
    fn live_prefix_requires_an_exact_extension() {
        assert!(extends_history(&[1, 2], &[1, 2, 3]));
        assert!(!extends_history(&[], &[1]));
        assert!(!extends_history(&[1, 2], &[1, 2]));
        assert!(!extends_history(&[1, 2], &[1]));
        assert!(!extends_history(&[1, 2], &[1, 3, 4]));
    }

    #[test]
    fn partial_chunks_only_process_new_tokens() {
        let ids = (0..517).collect::<Vec<u32>>();
        for width in [1, 3, 32, 64, 127, 128, 256, 512] {
            for n in [1, 2, 63, 64, 65, 128, 129, 512, 517] {
                for reused in 0..n {
                    let (chunks, tail) = prefill_parts(&ids[..n], reused, width);
                    let mut pos = reused;
                    for chunk in chunks {
                        assert_eq!(chunk, &ids[pos..pos + chunk.len()]);
                        pos += chunk.len();
                        assert_eq!(pos % width.min(SLIDING_WINDOW), 0);
                    }
                    assert_eq!(tail, &ids[pos..n]);
                    assert!((1..=width).contains(&tail.len()));
                }
            }
        }
    }
    #[test]
    fn saves_complete_groups_periodically_and_near_the_tail() {
        assert!(should_save(128, 0, 20000, 128));
        assert!(!should_save(256, 128, 20000, 128));
        assert!(should_save(512, 0, 20000, 128));
        assert!(!should_save(513, 0, 20000, 128));
        assert!(should_save(1152, 1024, 1246, 128));
        assert!(!should_save(1152, 1152, 1246, 128));
    }

    #[test]
    fn sixteen_k_prompt_fits_one_pass() {
        let ids = vec![0; 16385];
        for (len, count, tail) in [(16383, 0, 16383), (16384, 0, 16384), (16385, 1, 1)] {
            let (full, last) = prefill_parts(&ids[..len], 0, 16384);
            assert_eq!(full.count(), count);
            assert_eq!(last.len(), tail);
        }
    }

    #[test]
    fn wide_pass_includes_the_previous_checkpoint_window() {
        let ids = [0; 7000];
        for reused in [0, 128, 6656, 6784] {
            let (chunks, tail) = prefill_parts(&ids, reused, 8192);
            assert_eq!(chunks.count(), 0);
            assert_eq!(tail.len(), 7000 - reused);
        }
    }

    #[test]
    fn wide_batches_keep_two_nearby_restore_points() {
        let ids = [0; 1246];
        let (chunks, tail) = prefill_parts(&ids, 0, 512);
        let lengths = chunks.map(|x| x.len()).collect::<Vec<_>>();
        assert_eq!(lengths, [512, 512]);
        assert_eq!(tail.len(), 222);
    }

    #[test]
    fn one_wide_pass_for_aligned_windows_only() {
        let ids = [0; 640];
        for start in [0, 128] {
            let (chunks, tail) = prefill_parts(&ids[..start + 512], start, 512);
            assert_eq!(chunks.count(), 0);
            assert_eq!(tail.len(), 512);
        }
        let (chunks, tail) = prefill_parts(&ids[..513], 1, 512);
        assert_eq!(chunks.map(|x| x.len()).collect::<Vec<_>>(), [511]);
        assert_eq!(tail.len(), 1);
    }

    #[test]
    fn aligned_suffix_uses_the_fewest_wide_passes() {
        let ids = vec![0; 3 * 8192 + 128];
        for reused in [0, 128, 6912] {
            for n in [129, 511, 512, 8191, 8192, 8193, 8448, 16384, 16512] {
                let (chunks, tail) = prefill_parts(&ids[..reused + n], reused, 8192);
                let mut pos = reused;
                for chunk in chunks {
                    assert_eq!(chunk.len(), 8192);
                    pos += chunk.len();
                }
                assert_eq!(pos + tail.len(), reused + n);
                assert!((1..=8192).contains(&tail.len()));
            }
        }
    }

    #[test]
    fn long_edit_falls_back_to_previous_batch_without_losing_short_rollback() {
        let history = vec![1; 56871];
        let mut prompt = history.clone();
        let mut end = Snapshot {
            len: 56832,
            lower_only: false,
            previous_window: true,
            local: vec![],
            features: vec![],
        };
        let batch = Snapshot {
            len: 49152,
            lower_only: false,
            previous_window: false,
            local: vec![],
            features: vec![],
        };
        assert_eq!(end.matched_len(&history, &prompt), 56832);
        prompt[56800] = 2;
        assert_eq!(end.matched_len(&history, &prompt), 56704);
        prompt[55326] = 2;
        assert_eq!(end.matched_len(&history, &prompt), 0);
        assert_eq!(batch.matched_len(&history, &prompt), 49152);
        end.truncate(56704);
        assert_eq!(end.matched_len(&history, &history[..56704]), 0);
        prompt[0] = 2;
        assert_eq!(batch.matched_len(&history, &prompt), 0);
    }

    #[test]
    fn lower_snapshot_requires_a_wide_first_pass() {
        let prompt = vec![7; 56873];
        let resume = |len, boundary, n, cap| {
            can_resume_lower(
                len,
                boundary,
                &prompt[..n],
                cap,
                super::super::residual::resets_upper,
            )
        };
        assert!(resume(49152, 128, 56873, 16384));
        assert!(!resume(49152, 50048, 56873, 16384));
        assert!(!resume(49152, 0, 49152, 16384));
        assert!(!resume(49152, 0, 49280, 16384));
        assert!(!resume(49152, 0, 56873, 2048));
        // An unaligned history can produce a short first pass even
        // when the total remaining text is longer than the window.
        assert!(!resume(49150, 0, 53633, 4096));
    }

    #[test]
    fn cancellation_never_promotes_incomplete_state() {
        let snapshot = |len, lower_only| Snapshot {
            len,
            lower_only,
            previous_window: false,
            local: vec![],
            features: vec![],
        };
        for earlier in [None, Some(snapshot(128, false)), Some(snapshot(8192, true))] {
            let expected = earlier
                .as_ref()
                .filter(|s| !s.lower_only)
                .map_or(0, |s| s.len);
            let mut cache = Prefix {
                latest: snapshot(16384, true),
                earlier,
                system: None,
                boundary: 0,
            };
            cache.discard_incomplete();
            assert_eq!(cache.latest.len, expected);
            cache.discard_incomplete();
            assert_eq!(cache.latest.len, expected);
        }
    }

    #[test]
    fn snapshot_requires_a_complete_exact_prefix_and_a_tail() {
        let s = Snapshot {
            len: 2,
            lower_only: false,
            previous_window: false,
            local: vec![],
            features: vec![],
        };
        assert!(s.matches(&[1, 2, 3], &[1, 2, 4]));
        assert!(!s.matches(&[1, 2, 3], &[1, 4, 3]));
        assert!(!s.matches(&[1, 2, 3], &[1, 2]));
        assert!(!s.matches(&[1], &[1, 2, 3]));
    }
}
