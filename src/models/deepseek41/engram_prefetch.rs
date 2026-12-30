//! Bounded page hints for one upcoming Engram lookup. Hints never supply
//! values to the model, and generation never waits for their completion.
use super::{DeepSeek41, ENGRAM_ROWS, Engram};
use crate::gguf::Gguf;
use io_uring::{IoUring, opcode, squeue, types};
use std::{
    collections::hash_map::DefaultHasher,
    fs::File,
    hash::{Hash, Hasher},
    io,
    os::fd::AsRawFd,
};

const TABLE: &str = "per_layer_token_embd.weight";

pub(super) struct Hints {
    ring: IoUring,
    file: File,
    page: u64,
    row_bytes: usize,
    pending: usize,
}

impl Hints {
    pub(super) fn new(model: &Gguf) -> io::Result<Self> {
        let row_bytes =
            usize::try_from(model.tensor(TABLE)?.row_bytes).map_err(io::Error::other)?;
        let part = model.row_read(TABLE, 0, row_bytes)?;
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        if page <= 0 || row_bytes > page as usize {
            return Err(io::Error::other("invalid Engram page size"));
        }
        Ok(Self {
            ring: IoUring::new(64)?,
            file: model.clone_shards()?.swap_remove(part.shard),
            page: page as u64,
            row_bytes,
            pending: 0,
        })
    }

    fn issue(&mut self, model: &Gguf, rows: [u64; ENGRAM_ROWS]) -> io::Result<usize> {
        self.pending -= self.ring.completion().count();
        if self.pending != 0 {
            // A partial submit may leave hints in the SQ.
            if !self.ring.submission().is_empty() {
                self.ring.submit()?;
            }
            return Ok(0);
        }
        let mut pages = [0; ENGRAM_ROWS * 2];
        let mut n = 0;
        for row in rows {
            let part = model.row_read(TABLE, row, self.row_bytes)?;
            for page in part.offset / self.page..=(part.offset + part.bytes as u64 - 1) / self.page
            {
                if !pages[..n].contains(&page) {
                    pages[n] = page;
                    n += 1;
                }
            }
        }
        for page in &pages[..n] {
            let entry = opcode::Fadvise::new(
                types::Fd(self.file.as_raw_fd()),
                self.page as i64,
                libc::POSIX_FADV_WILLNEED,
            )
            .offset(page * self.page)
            .build()
            .flags(squeue::Flags::ASYNC);
            // SAFETY: no borrowed pointers. The ring is dropped before the fd.
            unsafe { self.ring.submission().push(&entry) }
                .map_err(|_| io::Error::other("Engram queue full"))?;
        }
        self.pending = n;
        self.ring.submit()?;
        Ok(n)
    }
}

impl Engram {
    pub(super) fn slot(rows: &[u64; ENGRAM_ROWS], count: usize) -> usize {
        let mut hasher = DefaultHasher::new();
        rows.hash(&mut hasher);
        hasher.finish() as usize % count
    }
}

impl DeepSeek41<'_> {
    pub(super) fn prepare_engram(
        &mut self,
        module: usize,
        start: usize,
        count: usize,
    ) -> io::Result<()> {
        if self.engram.hints.is_some() {
            if count == 1 {
                self.hint_engram(module);
            }
            return Ok(());
        }
        self.start_engram_reads(module, start, count)?;
        Ok(())
    }

    fn start_engram_reads(&mut self, module: usize, start: usize, count: usize) -> io::Result<()> {
        const WINDOW: usize = crate::packed_gpu::MAX_OUTPUT_WINDOW;
        if count > WINDOW {
            return Ok(());
        }
        let Some(reader) = self.gpu.row_reader() else {
            return Ok(());
        };
        let mut keys = [[0; ENGRAM_ROWS]; WINDOW];
        let mut n = 0;
        for position in start..start + count {
            let rows = self.engram.rows(module, &self.history[..=position]);
            if let Some(slots) = self.engram.projections.get(module)
                && slots[Engram::slot(&rows, slots.len())]
                    .as_ref()
                    .is_some_and(|e| e.rows == rows && e.round_input == self.q8_engram)
            {
                continue;
            }
            if !keys[..n].contains(&rows) {
                keys[n] = rows;
                n += 1;
            }
        }
        if n != 0 {
            reader.start(self.model, TABLE, keys[..n].as_flattened())?;
        }
        Ok(())
    }

    fn hint_engram(&mut self, module: usize) {
        let rows = self.engram.rows(module, &self.history);
        if let Some(slots) = self.engram.projections.get(module)
            && slots[Engram::slot(&rows, slots.len())]
                .as_ref()
                .is_some_and(|e| e.rows == rows && e.round_input == self.q8_engram)
        {
            return;
        }
        match self.engram.hints.as_mut().unwrap().issue(self.model, rows) {
            Ok(pages) => {
                if let Some(p) = &mut self.profile {
                    p.engram_hint_pages += pages as u64;
                }
            }
            Err(_) => self.engram.hints = None,
        }
    }

    // The two tables depend only on input history. Touch each unique row
    // once while earlier layers run. The normal lookup remains authoritative.
    pub(super) fn warm_engram<T>(&mut self, start: usize, run: impl FnOnce(&mut Self) -> T) -> T {
        use std::sync::atomic::{AtomicBool, Ordering};
        // On GB10, overlap this extra table traffic only when no expert
        // reads will compete for the same drive during prefill.
        #[cfg(feature = "cuda")]
        if !self.resident_experts_only {
            return run(self);
        }
        let n = self.history.len() - start;
        if !(512..=self.prefill_capacity()).contains(&n)
            || !self.q8_engram
            || self.gpu.row_reader().is_none()
        {
            return run(self);
        }
        let model = self.model;
        let Ok(bytes @ 1..=512) = model.tensor(TABLE).map(|tensor| tensor.row_bytes as usize)
        else {
            return run(self);
        };
        let mut rows = Vec::with_capacity(n * ENGRAM_ROWS * 2);
        for module in 0..self.engram.layers.len() {
            let mut seen = std::collections::HashSet::with_capacity(n * ENGRAM_ROWS);
            for pos in start..self.history.len() {
                for row in self.engram.rows(module, &self.history[..=pos]) {
                    if seen.insert(row) {
                        rows.push(row);
                    }
                }
            }
            if module == 0 && rows.len() < 1024 {
                return run(self);
            }
        }
        let stop = AtomicBool::new(false);
        let cancel = self.cancelled.clone();
        std::thread::scope(|scope| {
            let _worker = std::thread::Builder::new().spawn_scoped(scope, || {
                let Ok(mut reader) = crate::gguf::gather::Gather::new() else {
                    return;
                };
                let mut buf = vec![0; 256 * bytes];
                for part in rows.chunks(256) {
                    if stop.load(Ordering::Relaxed) || cancel.load(Ordering::Relaxed) {
                        break;
                    }
                    if !matches!(
                        reader.read(model, TABLE, part, &mut buf[..part.len() * bytes]),
                        Ok(true)
                    ) {
                        break;
                    }
                }
            });
            let result = run(self);
            stop.store(true, Ordering::Relaxed);
            result
        })
    }
}
