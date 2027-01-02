//! Prompt matching and execution are shared. The backend owns the saved
//! states and decides which checkpoints are usable with its KV storage.
use super::*;

pub(super) fn common_prefix(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

// Always leave a token for computing the next distribution.
pub(super) fn reusable_prefix(saved: &[u32], keys: &[u32]) -> usize {
    common_prefix(saved, &keys[..keys.len() - 1])
}

fn live_prefix(pos: usize, history: &[u32], keys: &[u32]) -> usize {
    if history.len() == pos && pos < keys.len() && keys.starts_with(history) {
        pos
    } else {
        0
    }
}

fn next_end<const STEP: usize>(pos: usize, limit: usize, boundaries: [usize; 2]) -> usize {
    let mut end = limit.min((pos / STEP + 1) * STEP);
    for split in boundaries {
        if pos < split {
            end = end.min(split);
        }
    }
    end
}

pub(super) struct Prefill<'a, F> {
    ids: &'a [u32],
    pub(super) keys: std::borrow::Cow<'a, [u32]>,
    pub(super) live: usize,
    progress: &'a Progress,
    cancelled: F,
}

impl<'a, F: Fn() -> bool> Prefill<'a, F> {
    pub(super) fn new(
        session: &Session,
        ids: &'a [u32],
        history: &[u32],
        progress: &'a Progress,
        cancelled: F,
    ) -> Self {
        let keys = session.cache_ids(ids);
        let live = live_prefix(session.pos as usize, history, &keys);
        Self {
            ids,
            keys,
            live,
            progress,
            cancelled,
        }
    }

    // Keep the interval and save callback statically dispatched. Only the
    // checkpoint gets image-tagged keys; the model receives vocabulary IDs.
    pub(super) fn extend<const STEP: usize>(
        &self,
        session: &mut Session,
        range: std::ops::Range<usize>,
        boundaries: [usize; 2],
        mut save: impl FnMut(&Session, &[u32]) -> Result<()>,
    ) -> Result<()> {
        let mut pos = range.start;
        while pos < range.end {
            let end = next_end::<STEP>(pos, range.end, boundaries);
            session.prompt_until(&self.ids[pos..end], false, &self.cancelled)?;
            save(session, &self.keys[..end])?;
            self.progress.prefill();
            pos = end;
        }
        Ok(())
    }

    pub(super) fn finish(self, session: &mut Session, pos: usize) -> Result<()> {
        if (self.cancelled)() {
            return Err("cancelled".into());
        }
        session.prompt_until(&self.ids[pos..], true, self.cancelled)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn match_excludes_prediction_and_changed_image() {
        let ids = [1, 3, 0x80000001, 13, 4];
        let mut other = ids;
        other[2] += 1;
        assert_eq!(reusable_prefix(&ids, &ids), 4);
        assert_eq!(reusable_prefix(&ids, &other), 2);
        assert_eq!(live_prefix(4, &ids[..4], &other), 0);
        assert_eq!(live_prefix(4, &ids[..4], &ids), 4);
        assert_eq!(live_prefix(3, &ids[..4], &ids), 0);
        assert_eq!(live_prefix(5, &ids, &ids), 0);
    }

    #[test]
    fn preserve_backend_chunk_boundaries() {
        fn ends<const STEP: usize>(mut pos: usize, limit: usize, splits: [usize; 2]) -> Vec<usize> {
            let mut out = vec![];
            while pos < limit {
                let end = next_end::<STEP>(pos, limit, splits);
                assert!(end > pos);
                out.push(end);
                pos = end;
            }
            out
        }
        assert_eq!(
            ends::<8192>(120, 20000, [9523, 0]),
            [8192, 9523, 16384, 20000]
        );
        assert_eq!(
            ends::<16384>(0, 20000, [9523, 120]),
            [120, 9523, 16384, 20000]
        );
        assert_eq!(ends::<16384>(16384, 32769, [16384, 32768]), [32768, 32769]);
        assert!(ends::<8192>(8192, 8192, [0, 0]).is_empty());
    }
}
