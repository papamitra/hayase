//! On a discrete GPU keep only recurrent state in RAM. The attention and
//! index rows are append-only, so checkpoints belong to ONE live KV lineage.
use super::*;
#[path = "parking.rs"]
mod parking;
use crate::models::nemochonk::gpu::cudaMemcpy;

// Preserve the 16K wide HIP prefill. A 256K context needs at most 16
// periodic snapshots plus the system boundary and the latest prompt tail.
const INTERVAL: usize = 16384;

struct Snapshot {
    end: usize,
    data: Vec<u8>,
}

fn regions(session: &Session) -> impl Iterator<Item = (Ptr, usize)> + '_ {
    let bytes = unsafe { nc_history_bytes() };
    let recurrent = session.model.stages.iter().filter_map(move |stage| {
        let mixer = stage.mixer.as_ref()?;
        (!mixer.cq.is_null()).then_some((stage.state, bytes))
    });
    recurrent.chain(
        session
            .model
            .mtp
            .iter()
            .flat_map(|m| [(m.last, 3072 * 4), (m.list, 2048 * 4)]),
    )
}

impl Snapshot {
    fn transfer(&mut self, session: &Session, restore: bool) -> Result<()> {
        let mut offset = 0;
        for (device, size) in regions(session) {
            let host = self.data[offset..offset + size].as_mut_ptr().cast();
            // Synchronous copies: a subsequent prompt may immediately reuse
            // either the device state or the host allocation.
            ok(unsafe {
                if restore {
                    cudaMemcpy(device, host, size, 1)
                } else {
                    cudaMemcpy(host, device, size, 2)
                }
            })?;
            offset += size;
        }
        Ok(())
    }
}

pub(super) struct Checkpoints {
    ids: Vec<u32>,
    saved: Vec<Snapshot>,
    bytes: usize,
    parking: parking::Parking,
    pub(super) document: usize,
}

impl Checkpoints {
    pub(super) fn new(session: &Session) -> Self {
        Self {
            parking: parking::Parking::new(),
            document: 0,
            ids: Vec::new(),
            saved: Vec::new(),
            bytes: regions(session).map(|(_, size)| size).sum(),
        }
    }

    fn rewind(&mut self, ids: &[u32], live: usize) -> usize {
        // Always recompute at least one token for the output distribution.
        let common = self
            .ids
            .iter()
            .zip(&ids[..ids.len() - 1])
            .take_while(|(a, b)| a == b)
            .count();
        self.saved.retain(|s| s.end <= common);
        let start = live.max(self.saved.last().map_or(0, |s| s.end));
        // Invalidate before any KV write, even if prefill is later cancelled.
        self.ids.truncate(common.min(start));
        start
    }

    fn save(&mut self, session: &Session, ids: &[u32]) -> Result<()> {
        let mut data = Vec::new();
        if crate::memory::host_available() < (4usize << 30) + self.bytes
            || data.try_reserve_exact(self.bytes).is_err()
        {
            return Ok(());
        }
        data.resize(self.bytes, 0);
        let mut snapshot = Snapshot {
            end: ids.len(),
            data,
        };
        snapshot.transfer(session, false)?;
        self.ids.extend_from_slice(&ids[self.ids.len()..]);
        self.saved.push(snapshot);
        Ok(())
    }

    pub(super) fn prepare(
        &mut self,
        session: &mut Session,
        ids: &[u32],
        boundary: usize,
        history: &[u32],
        progress: &Progress,
        cancelled: impl Fn() -> bool,
    ) -> Result<usize> {
        let keys = session.cache_ids(ids);
        let live = if history.len() == session.pos as usize
            && history.len() < ids.len()
            && keys.starts_with(history)
        {
            history.len()
        } else {
            0
        };
        self.switch(session, &keys, boundary, live)?;
        let start = self.rewind(&keys, live);
        if start == 0 {
            session.reset_chat()?;
        } else if start > live {
            self.saved.last_mut().unwrap().transfer(session, true)?;
            session.pos = start as u32;
        }
        let tail = ids.len() - 1;
        // Replace the previous unaligned tail instead of retaining one
        // snapshot per conversation turn.
        self.saved.retain(|s| {
            s.end % INTERVAL == 0 || s.end == boundary || s.end == self.document || s.end == tail
        });
        let mut pos = start;
        while pos < tail {
            let mut end = tail.min((pos / INTERVAL + 1) * INTERVAL);
            if pos < self.document {
                end = end.min(self.document);
            }
            if pos < boundary {
                end = end.min(boundary);
            }
            session.prompt_until(&ids[pos..end], false, &cancelled)?;
            self.save(session, &keys[..end])?;
            progress.prefill();
            pos = end;
        }
        if cancelled() {
            return Err("cancelled".into());
        }
        session.prompt_until(&ids[pos..], true, cancelled)?;
        Ok(start)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cache() -> Checkpoints {
        Checkpoints {
            ids: vec![1; 118944],
            saved: [1024, INTERVAL, 2 * INTERVAL, 118944]
                .into_iter()
                .map(|end| Snapshot { end, data: vec![] })
                .collect(),
            bytes: 0,
            parking: Default::default(),
            document: 0,
        }
    }

    #[test]
    fn omitted_reasoning_and_live_continuation() {
        let mut ids = vec![1; 124857];
        ids[118945] = 7;
        assert_eq!(cache().rewind(&ids, 0), 118944);
        assert_eq!(cache().rewind(&ids, 120314), 120314);
        assert_eq!(cache().rewind(&ids[..118944], 0), 2 * INTERVAL);
    }

    #[test]
    fn overwritten_kv_cannot_be_restored_after_cancellation() {
        let mut c = cache();
        let original = c.ids.clone();
        let mut edited = original.clone();
        edited[INTERVAL + 3] = 2;
        assert_eq!(c.rewind(&edited, 0), INTERVAL);
        assert_eq!(c.rewind(&original, 0), INTERVAL);
        assert_eq!(c.rewind(&[3, 4], 0), 0);
        assert_eq!(c.rewind(&original, 0), 0);
    }

    #[test]
    #[ignore = "requires R9700 and NC_MODEL"]
    fn nc_host_resume() -> Result<()> {
        unsafe extern "C" {
            fn nc_copy_logits(s: Ptr, host: *mut f32) -> i32;
        }
        let path = std::env::var_os("NC_MODEL").ok_or("NC_MODEL")?;
        let mut loader = Loader::open(Path::new(&path))?;
        loader.context = SERVER_CONTEXT;
        loader.depth = 2;
        loader.bind(None)?;
        let mut engine = Session::new(loader, None)?;
        engine.graphs = Some([None, None]);
        let mut cache = Checkpoints::new(&engine);
        let mut run = |cache: &mut Checkpoints, ids: &[u32], expected| -> Result<_> {
            let hit = cache.prepare(&mut engine, ids, 256, &[], &Progress::default(), || false)?;
            assert_eq!(hit, expected);
            let mut logits = vec![0f32; 262144];
            ok(unsafe { nc_copy_logits(engine.scratch.0, logits.as_mut_ptr()) })?;
            assert!(logits.iter().all(|x| x.is_finite()));
            let mut out = Vec::new();
            engine.generate_chat(16, true, None, |id| {
                out.push(id);
                Ok(())
            })?;
            Ok((logits, out))
        };
        let mut ids = vec![1234; INTERVAL + 129];
        ids[0] = 1;
        let first = run(&mut cache, &ids, 0)?;
        let again = run(&mut cache, &ids, ids.len() - 1)?;
        assert!(first == again);
        let mut other = ids.clone();
        other[1] = 4321;
        run(&mut cache, &other, 0)?;
        assert!(first == run(&mut cache, &ids, ids.len() - 1)?);
        cache.ids.clear();
        cache.saved.clear();
        cache.parking = Default::default();
        run(&mut cache, &ids, 0)?;
        ids[INTERVAL + 5] = 4321;
        let restored = run(&mut cache, &ids, INTERVAL)?;
        cache.saved.clear();
        assert!(restored == run(&mut cache, &ids, 0)?);
        Ok(())
    }
}
