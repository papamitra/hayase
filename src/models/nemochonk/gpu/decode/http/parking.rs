// A parked conversation must own its attention rows. A recurrent
// checkpoint alone is only valid while its original KV is still live.
use super::*;
use std::collections::VecDeque;

#[derive(Default)]
pub(super) struct Parking {
    entries: VecDeque<Entry>,
    limit: usize,
}
struct Entry {
    ids: Vec<u32>,
    state: Snapshot,
    kv: Vec<u8>,
}
impl Entry {
    fn size(&self) -> usize {
        self.ids.len() * 4 + self.state.data.len() + self.kv.len()
    }
}
fn rows(session: &Session, end: usize) -> impl Iterator<Item = (Ptr, usize)> + '_ {
    let layers = session.model.stages.iter().filter_map(|stage| {
        stage
            .mixer
            .as_ref()
            .filter(|m| m.cq.is_null())
            .map(|m| (stage.state, m.keys))
    });
    layers
        .chain(session.model.mtp.iter().map(|m| (m.cache, m.mixer.keys)))
        .flat_map(move |(kv, keys)| {
            [
                (kv, end * 512 * 4),
                (keys, end.next_multiple_of(32) * KEY_ROW_BYTES),
            ]
        })
        .filter(|(p, _)| !p.is_null())
}
fn transfer(session: &Session, end: usize, data: &mut [u8], restore: bool) -> Result<()> {
    let mut offset = 0;
    for (gpu, n) in rows(session, end) {
        let host = data[offset..offset + n].as_mut_ptr().cast();
        ok(unsafe {
            if restore {
                cudaMemcpy(gpu, host, n, 1)
            } else {
                cudaMemcpy(host, gpu, n, 2)
            }
        })?;
        offset += n;
    }
    Ok(())
}
impl Parking {
    pub(super) fn new() -> Self {
        let available = crate::memory::host_available().saturating_sub(4usize << 30);
        let limit = std::env::var("HAYASE_NC_PARK_MIB")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map(|v| v.saturating_mul(1 << 20))
            .unwrap_or((available / 4).min(4usize << 30));
        Self {
            limit: limit.min(available),
            ..Default::default()
        }
    }
    fn take(&mut self, ids: &[u32], active: usize) -> Option<Entry> {
        let index = self
            .entries
            .iter()
            .enumerate()
            .filter(|(_, p)| {
                p.ids.len() > active && p.ids.len() < ids.len() && ids.starts_with(&p.ids)
            })
            .max_by_key(|(_, p)| p.ids.len())?
            .0;
        self.entries.remove(index)
    }
    fn park(&mut self, session: &Session, ids: &[u32], state: &Snapshot) -> Result<()> {
        let end = state.end;
        let bytes = rows(session, end).map(|(_, n)| n).sum::<usize>();
        let need = bytes + state.data.len() + 4 * end;
        if need > self.limit {
            return Ok(());
        }
        while self.entries.len() >= 8
            || self.entries.iter().map(Entry::size).sum::<usize>() + need > self.limit
        {
            self.entries.pop_front();
        }
        if crate::memory::host_available() < (4usize << 30) + need {
            return Ok(());
        }
        let mut kv = Vec::new();
        let mut data = Vec::new();
        let mut prefix = Vec::new();
        if kv.try_reserve_exact(bytes).is_err()
            || data.try_reserve_exact(state.data.len()).is_err()
            || prefix.try_reserve_exact(end).is_err()
        {
            return Ok(());
        }
        kv.resize(bytes, 0);
        transfer(session, end, &mut kv, false)?;
        data.extend_from_slice(&state.data);
        prefix.extend_from_slice(&ids[..end]);
        self.entries.push_back(Entry {
            ids: prefix,
            state: Snapshot { end, data },
            kv,
        });
        Ok(())
    }
}
impl Checkpoints {
    pub(super) fn switch(
        &mut self,
        session: &Session,
        ids: &[u32],
        boundary: usize,
        live: usize,
    ) -> Result<()> {
        if live > 0 || self.parking.limit == 0 {
            return Ok(());
        }
        let common = self
            .ids
            .iter()
            .zip(&ids[..ids.len() - 1])
            .take_while(|(a, b)| a == b)
            .count();
        let active = self
            .saved
            .iter()
            .rev()
            .find(|s| s.end <= common)
            .map_or(0, |s| s.end);
        let incoming = self.parking.take(ids, active);
        // Avoid copying a long KV on every edit or stripped reasoning turn.
        if let Some(previous) = self.saved.last()
            && previous.end > common
            && (incoming.is_some() || common <= boundary + 1)
        {
            self.parking.park(session, &self.ids, previous)?;
        }
        if let Some(mut incoming) = incoming {
            self.saved.clear();
            self.ids.clear();
            transfer(session, incoming.state.end, &mut incoming.kv, true)?;
            self.ids = incoming.ids;
            self.saved.push(incoming.state);
        }
        Ok(())
    }
}
#[test]
fn longest_exact_parked_prefix() {
    let mut p = Parking::default();
    for end in [3, 2, 4] {
        p.entries.push_back(Entry {
            ids: vec![1; end],
            state: Snapshot { end, data: vec![] },
            kv: vec![],
        });
    }
    assert!(p.take(&[1, 2, 1, 1], 0).is_none());
    assert!(p.take(&[1; 4], 3).is_none());
    assert_eq!(p.take(&[1; 4], 2).unwrap().state.end, 3);
}
