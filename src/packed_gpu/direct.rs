//! Read the three matrices of a missing expert concurrently on GB10.
//! Bypass the page cache so a second copy does not compete with CUDA for RAM.
use super::{
    Claim, Expert, PackedMatvec,
    aligned::{Alignment, read},
    pipeline::{PinnedBuffer, PinnedMemory, Pipeline},
    resident::host_available,
};
use crate::{gguf::Gguf, profile::elapsed_ns};
use io_uring::{IoUring, opcode, types};
use std::{
    collections::VecDeque,
    ffi::c_void,
    fs::File,
    io,
    os::fd::AsRawFd,
    sync::{Arc, mpsc},
    time::Instant,
};

// Three batches for reads, plus the same number of slots to absorb
// outstanding uploads. Decode and preload still submit one batch.
const READ_AHEAD_BATCHES: usize = 3;

struct Pending {
    route: (usize, usize),
    slot: usize,
    parts: mpsc::Receiver<(usize, PinnedMemory, io::Result<usize>)>,
}

impl Pending {
    fn upload(
        self,
        slots: &mut [PinnedBuffer; 3],
        claim: Claim,
        stream: Option<*mut c_void>,
        stats: Option<&mut crate::profile::GpuProfile>,
        timed: &mut Option<u64>,
    ) -> io::Result<()> {
        let start = (stats.is_some() || timed.is_some()).then(Instant::now);
        let mut enqueue_ns = 0;
        let mut status = Ok(());
        let mut count = 0;
        for (i, mem, offset) in self.parts {
            let slot = &mut slots[i];
            slot.return_from_read(mem);
            count += 1;
            // Keep receiving even after an error to recover all three buffers.
            if status.is_ok() {
                let t = start.map(|_| Instant::now());
                status = offset.and_then(|offset| {
                    slot.upload_range(claim.addresses[i], offset, claim.sizes[i], stream)
                });
                if let Some(t) = t {
                    enqueue_ns += elapsed_ns(t);
                }
            }
        }
        status?;
        if count != 3 {
            return Err(io::Error::other("incomplete direct read"));
        }
        if let (Some(total), Some(t)) = (timed, start) {
            *total += elapsed_ns(t).saturating_sub(enqueue_ns);
        }
        if let (Some(p), Some(t)) = (stats, start) {
            let bytes = claim.sizes.iter().sum::<usize>();
            let wait = elapsed_ns(t).saturating_sub(enqueue_ns);
            p.expert_read_ahead_hits += 1;
            p.expert_read_ahead_bytes += bytes;
            p.expert_read_ahead_wait_ns += wait;
            p.weight_read_ns += wait;
            p.weight_read_bytes += bytes;
            p.weight_read_calls += 3;
            p.parallel_weight_read_calls += 3;
            p.async_weight_enqueue_ns += enqueue_ns;
            p.async_weight_upload_bytes += bytes;
            if stream.is_some() {
                p.separate_weight_upload_bytes += bytes;
            }
        }
        Ok(())
    }
}

pub(super) struct DirectReader {
    // Drop the ring before freeing any registered CUDA allocations.
    ring: Option<IoUring>,
    in_flight: bool,
    alignment: Vec<Alignment>,
    files: Arc<[File]>,
    pending: VecDeque<Pending>,
    predicted: bool,
    slots: Vec<[PinnedBuffer; 3]>,
    batch_size: usize,
    capacities: [usize; 3],
}

impl Drop for DirectReader {
    fn drop(&mut self) {
        if self.in_flight {
            // A fatal ring transport failure prevents draining completions.
            // Do not recycle any potentially active DMA destination.
            std::mem::forget(std::mem::take(&mut self.slots));
        }
    }
}

impl DirectReader {
    // The ring owns the first batch until teardown. Use only the spare
    // staging slots for parallel prompt reads, even when the queue wraps.
    fn first_prefetch_slot(&self) -> usize {
        if self.ring.is_some() {
            self.batch_size
        } else {
            0
        }
    }

    pub(super) fn can_prefetch(&self) -> bool {
        self.first_prefetch_slot() < self.slots.len()
    }

    pub(super) fn mark_predicted(&mut self) -> usize {
        self.predicted = !self.pending.is_empty();
        self.pending.len()
    }

    pub(super) fn drain(&mut self) {
        self.predicted = false;
        self.discard_after(0);
    }

    fn discard_after(&mut self, keep: usize) {
        for pending in self.pending.drain(keep..) {
            for (i, mem, _) in pending.parts {
                self.slots[pending.slot][i].return_from_read(mem);
            }
        }
    }

    pub(super) fn bytes(&self) -> usize {
        self.slots.len() * self.capacities.iter().sum::<usize>()
    }

    pub(super) fn capacity(&self) -> usize {
        self.batch_size
    }
}

impl PackedMatvec {
    pub(crate) fn enable_fixed_reads(&mut self) -> io::Result<()> {
        let reader = self
            .direct
            .as_mut()
            .ok_or_else(|| io::Error::other("--io-uring on CUDA requires --direct-expert-reads"))?;
        // Fixed reads use only the first batch and never the prefetch queue.
        let ring = IoUring::new((reader.batch_size * 3).next_power_of_two() as u32)?;
        let mut buffers = Vec::new();
        for slots in &mut reader.slots[..reader.batch_size] {
            for (slot, cap) in slots.iter_mut().zip(reader.capacities) {
                let bytes = slot.prepare(cap)?;
                buffers.push(libc::iovec {
                    iov_base: bytes.as_mut_ptr().cast(),
                    iov_len: bytes.len(),
                });
            }
        }
        // SAFETY: the slots have stable addresses, are idle and owned by
        // DirectReader until after this ring is destroyed.
        unsafe { ring.submitter().register_buffers(&buffers) }.map_err(|e| {
            io::Error::new(e.kind(), format!("register fixed CUDA read buffers: {e}"))
        })?;
        reader.ring = Some(ring);
        Ok(())
    }

    pub(super) fn enable_direct_expert_reads(
        &mut self,
        model: &Gguf,
        cache: Option<&super::RoutedWeights>,
    ) -> io::Result<()> {
        let cache = cache.ok_or_else(|| io::Error::other("direct reads require a routed cache"))?;
        let super::aligned::Shards {
            files,
            alignment,
            extra,
        } = super::aligned::Shards::open(model)?;
        let capacities = cache.matrix_capacities().map(|n| n + extra);
        let budget = host_available() / 16;
        let bytes = capacities.iter().sum::<usize>();
        let count = self
            .weight_read_threads()
            .div_ceil(3)
            .clamp(1, super::MAX_EXPERT_BATCH);
        let mut slots = Vec::new();
        let depth = if self.parallel_weight_reads {
            2 * READ_AHEAD_BATCHES * count
        } else {
            count
        };
        for _ in 0..depth.min(budget / bytes) {
            let [gate, up, down] = capacities.map(PinnedBuffer::new);
            match (gate, up, down) {
                (Ok(g), Ok(u), Ok(d)) => slots.push([g, u, d]),
                (Err(e), _, _) | (_, Err(e), _) | (_, _, Err(e))
                    if !slots.is_empty() && e.kind() == io::ErrorKind::OutOfMemory =>
                {
                    break;
                }
                (Err(e), _, _) | (_, Err(e), _) | (_, _, Err(e)) => return Err(e),
            }
        }
        if slots.is_empty() {
            return Err(io::Error::other("insufficient RAM for direct expert reads"));
        }
        self.direct = Some(DirectReader {
            ring: None,
            in_flight: false,
            alignment,
            files: files.into(),
            predicted: false,
            pending: VecDeque::with_capacity(slots.len()),
            batch_size: count.min(slots.len()),
            slots,
            capacities,
        });
        Ok(())
    }

    pub(crate) fn validate_direct_prediction(&self) -> io::Result<()> {
        if !self
            .direct
            .as_ref()
            .is_some_and(|reader| reader.ring.is_none())
            || !self.parallel_weight_reads
            || self.host_experts.is_some()
        {
            return Err(io::Error::other(
                "--layer-lookahead requires parallel CUDA direct reads without fixed buffers or host cache",
            ));
        }
        Ok(())
    }
    // Read into the existing host slots while the shared
    // and resident experts run. Do not evict anything until the ordinary claim.
    pub(super) fn start_direct_reads<'a>(
        &mut self,
        model: &Gguf,
        experts: &mut (impl Iterator<Item = &'a Expert<'a>> + Clone),
    ) -> io::Result<()> {
        let (Some(reader), Some(cache), Some(pool)) =
            (&mut self.direct, &self.routed, &self.cpu_worker_pool)
        else {
            return Ok(());
        };
        if std::mem::take(&mut reader.predicted) {
            // Only consume an exact prefix. A mismatch may otherwise force a
            // synchronous fallback for all remaining slots in this batch.
            let mut actual = experts.clone();
            let mut keep = 0;
            for p in &reader.pending {
                if actual.find_map(|e| {
                    let r = e.routed?;
                    if self.iq_tier.as_ref().is_some_and(|t| t.contains(r)) {
                        return None;
                    }
                    cache.missing_sizes(r.0, r.1).map(|_| r)
                }) != Some(p.route)
                {
                    break;
                }
                keep += 1;
                *experts = actual.clone();
            }
            if keep < reader.pending.len() {
                let started = self.read_wait_ns.map(|_| Instant::now());
                reader.discard_after(keep);
                if let (Some(total), Some(t)) = (&mut self.read_wait_ns, started) {
                    *total += elapsed_ns(t);
                }
            }
        }
        // Leave spare slots for refills so a new read need not wait on
        // the upload just submitted. Use all slots if memory is tight.
        let base = reader.first_prefetch_slot();
        let available = reader.slots.len() - base;
        let limit = available.min(READ_AHEAD_BATCHES * reader.batch_size);
        while reader.pending.len() < limit
            && let Some(work) = experts.next()
        {
            let Some(route @ (layer, id)) = work.routed else {
                continue;
            };
            if self.iq_tier.as_ref().is_some_and(|t| t.contains(route)) {
                continue;
            }
            let Some(sizes) = cache.missing_sizes(layer, id) else {
                continue;
            };
            // Pending reads occupy consecutive slots in issue order, including
            // when a GPU batch consumes only part of the queue.
            let slot = reader
                .pending
                .back()
                .map_or(base, |p| base + (p.slot + 1 - base) % available);
            let (tx, parts) = mpsc::channel();
            reader.pending.push_back(Pending { route, slot, parts });
            for (i, (name, row)) in work.sources.iter().enumerate() {
                let part = model.row_read(name, *row, sizes[i])?;
                let start = self.profile.is_some().then(Instant::now);
                let mut mem = reader.slots[slot][i].take_for_read()?;
                if let (Some(p), Some(t)) = (&mut self.profile, start) {
                    p.stats.pinned_buffer_wait_ns += elapsed_ns(t);
                }
                let tx = tx.clone();
                let files = Arc::clone(&reader.files);
                let alignment = reader.alignment[part.shard];
                pool.spawn(move || {
                    let result = read(&files, &part, mem.as_mut_slice(), alignment);
                    drop(files);
                    let _ = tx.send((i, mem, result));
                });
            }
        }
        Ok(())
    }

    pub(super) fn flush_direct_preload(
        &mut self,
        model: &Gguf,
        pending: &mut Vec<(Expert<'_>, Claim)>,
    ) -> io::Result<()> {
        if pending.iter().any(|(_, claim)| claim.is_compact()) {
            for chunk in pending.chunks(super::MAX_Q8_BATCH) {
                let raw = chunk
                    .iter()
                    .enumerate()
                    .map(|(i, (_, claim))| claim.raw_slot(i))
                    .collect::<io::Result<Vec<_>>>()?;
                self.upload_direct_experts(
                    model,
                    chunk.iter().zip(&raw).map(|((e, _), c)| (e, *c)),
                )?;
                for ((_, claim), stage) in chunk.iter().zip(raw) {
                    claim.pack(stage)?;
                }
            }
        } else {
            self.upload_direct_experts(
                model,
                pending.iter().map(|(expert, claim)| (expert, *claim)),
            )?;
        }
        pending.clear();
        Ok(())
    }

    pub(super) fn upload_direct_experts<'a>(
        &mut self,
        model: &Gguf,
        batch: impl ExactSizeIterator<Item = (&'a Expert<'a>, Claim)>,
    ) -> io::Result<()> {
        let reader = self.direct.as_mut().expect("direct reads enabled");
        if reader.in_flight {
            return Err(io::Error::other(
                "direct io_uring unavailable after failed submission",
            ));
        }
        if batch.len() > reader.capacity() {
            return Err(io::Error::other("too many direct expert reads"));
        }
        let copy = self.pipeline.as_ref().and_then(Pipeline::copy_stream);
        let mut batch = batch.peekable();
        // Resident-first ordering is stable within the misses. A split batch
        // can consume just the front of the queue, leaving the rest in flight.
        while let Some(next) = reader.pending.front() {
            let Some((_, claim)) = batch.peek() else {
                return Ok(());
            };
            if next.route != claim.route() {
                reader.drain();
                break;
            }
            let pending = reader.pending.pop_front().unwrap();
            let stream = copy.filter(|_| claim.copy_safe);
            let slots = &mut reader.slots[pending.slot];
            pending.upload(
                slots,
                *claim,
                stream,
                self.profile.as_mut().map(|p| &mut p.stats),
                &mut self.read_wait_ns,
            )?;
            batch.next();
        }
        if batch.len() == 0 {
            return Ok(());
        }
        let count = batch.len() * 3;
        let mut reads = Vec::with_capacity(count);
        let mut uploads = Vec::with_capacity(count);
        let mut separate = 0;
        let mut bytes = 0;
        let started = self.profile.is_some().then(Instant::now);
        for ((expert, claim), slots) in batch.zip(&mut reader.slots) {
            let stream = copy.filter(|_| claim.copy_safe);
            for (i, slot) in slots.iter_mut().enumerate() {
                let (name, first) = expert.sources[i];
                let part = model.row_read(name, first, claim.sizes[i])?;
                let (target, upload) =
                    slot.direct_read(claim.addresses[i], claim.sizes[i], stream)?;
                bytes += part.bytes;
                if stream.is_some() {
                    separate += part.bytes;
                }
                reads.push((part, target));
                uploads.push(Some(upload));
            }
        }
        if let (Some(p), Some(t)) = (&mut self.profile, started) {
            p.stats.pinned_buffer_wait_ns += elapsed_ns(t);
        }
        let started = (self.profile.is_some() || self.read_wait_ns.is_some()).then(Instant::now);
        let files = &reader.files;
        let alignment = &reader.alignment;
        let pool = self
            .cpu_worker_pool
            .as_ref()
            .filter(|_| self.parallel_weight_reads);
        let mut enqueue_ns = 0;
        let mut submit = |index: usize, target, offset| {
            let t = started.map(|_| Instant::now());
            uploads[index].take().expect("one upload per matrix")(target, offset)?;
            if let Some(t) = t {
                enqueue_ns += elapsed_ns(t);
            }
            Ok::<_, io::Error>(())
        };
        if let Some(ring) = &mut reader.ring {
            let mut prepared = Vec::with_capacity(count);
            for (i, (part, target)) in reads.iter_mut().enumerate() {
                let buffer = target.buffer();
                let range = alignment[part.shard].range(part, buffer)?;
                let entry = opcode::ReadFixed::new(
                    types::Fd(files[part.shard].as_raw_fd()),
                    buffer.as_mut_ptr().wrapping_add(range.start),
                    u32::try_from(range.bytes).map_err(io::Error::other)?,
                    i as u16,
                )
                .offset(range.offset)
                .build()
                .user_data(i as u64);
                prepared.push((range, entry));
            }
            reader.in_flight = true;
            for (_, entry) in &prepared {
                // SAFETY: entries use distinct registered slots in registration
                // order. All CQEs are drained before slots return to CUDA.
                unsafe { ring.submission().push(entry) }
                    .map_err(|_| io::Error::other("direct ring full"))?;
            }
            let mut results = vec![0; count];
            let mut pending = count;
            while pending > 0 {
                match ring.submit_and_wait(1) {
                    Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                    Err(e) => return Err(e),
                    Ok(_) => {}
                }
                for c in ring.completion() {
                    results[c.user_data() as usize] = c.result();
                    pending -= 1;
                }
            }
            reader.in_flight = false;
            for (i, (_, target)) in reads.into_iter().enumerate() {
                if results[i] < 0 {
                    return Err(io::Error::from_raw_os_error(-results[i]));
                }
                submit(
                    i,
                    target,
                    prepared[i].0.checked_offset(results[i] as usize)?,
                )?;
            }
            if let Some(profile) = &mut self.profile {
                profile.stats.io_uring_reads += count as u64;
            }
        } else if let Some(pool) = pool {
            // All destinations are distinct. Queue each matrix as soon as the
            // read finishes. The compute stream still waits for all matrices.
            pool.in_place_scope(|scope| {
                let (tx, rx) = mpsc::channel();
                for (index, (part, mut target)) in reads.into_iter().enumerate() {
                    let tx = tx.clone();
                    scope.spawn(move |_| {
                        let result = read(files, &part, target.buffer(), alignment[part.shard]);
                        let _ = tx.send((index, target, result));
                    });
                }
                drop(tx);
                for (index, target, result) in rx {
                    submit(index, target, result?)?;
                }
                Ok::<_, io::Error>(())
            })?;
        } else {
            for (index, (part, mut target)) in reads.into_iter().enumerate() {
                let offset = read(files, &part, target.buffer(), alignment[part.shard])?;
                submit(index, target, offset)?;
            }
        }
        if let (Some(total), Some(t)) = (&mut self.read_wait_ns, started) {
            *total += elapsed_ns(t).saturating_sub(enqueue_ns);
        }
        if let (Some(p), Some(t)) = (&mut self.profile, started) {
            p.stats.weight_read_ns += elapsed_ns(t).saturating_sub(enqueue_ns);
            p.stats.weight_read_bytes += bytes;
            p.stats.weight_read_calls += count as u64;
            if pool.is_some() || reader.ring.is_some() {
                p.stats.parallel_weight_read_calls += count as u64;
            }
            p.stats.async_weight_enqueue_ns += enqueue_ns;
            p.stats.async_weight_upload_bytes += bytes;
            p.stats.separate_weight_upload_bytes += separate;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{gguf::RowRead, packed_gpu::aligned::ALIGN};
    use std::{io::Write, os::unix::fs::OpenOptionsExt};

    #[test]
    #[ignore = "requires CUDA and a filesystem supporting direct reads"]
    fn direct_reads_preserve_unaligned_rows_and_check_eof() -> io::Result<()> {
        let path = std::env::temp_dir().join(format!("hayase-{}-direct", std::process::id()));
        let mut file = File::create_new(&path)?;
        std::fs::remove_file(&path)?;
        let data: Vec<u8> = (0..ALIGN * 6 + 97).map(|i| (i % 251) as u8).collect();
        file.write_all(&data)?;
        file.sync_data()?;
        let files = [File::options()
            .read(true)
            .custom_flags(libc::O_DIRECT)
            .open(format!("/proc/self/fd/{}", file.as_raw_fd()))?];
        let cap = data.len() + 3 * ALIGN;
        use super::super::{Buffer, check, ds_gpu_download};
        let device = Buffer::new(data.len())?;
        let mut slot = PinnedBuffer::new(cap)?;
        for (offset, bytes) in [
            (0, ALIGN),
            (ALIGN - 1, ALIGN + 2),
            (ALIGN + 96, 5 * ALIGN + 1),
            (data.len() - 1, 1),
        ] {
            let part = RowRead {
                shard: 0,
                offset: offset as u64,
                bytes,
            };
            let buf = &mut slot.prepare(cap)?[1..];
            let start = read(&files, &part, buf, Alignment::query(&files[0]))?;
            slot.upload_range(device.address, start + 1, bytes, None)?;
            let mut result = vec![0u8; bytes];
            check("read direct test result", unsafe {
                ds_gpu_download(result.as_mut_ptr().cast(), device.address, bytes)
            })?;
            assert_eq!(result, data[offset..offset + bytes]);
        }
        let part = RowRead {
            shard: 0,
            offset: data.len() as u64 - 10,
            bytes: 11,
        };
        assert_eq!(
            read(
                &files,
                &part,
                slot.prepare(cap)?,
                Alignment::query(&files[0])
            )
            .unwrap_err()
            .kind(),
            io::ErrorKind::UnexpectedEof
        );
        Ok(())
    }
    #[test]
    #[ignore = "requires CUDA and a filesystem supporting direct reads"]
    fn direct_expert_batch_matches_serial_misses_and_hits() -> io::Result<()> {
        compare_direct(false)
    }

    #[test]
    #[ignore = "requires CUDA, O_DIRECT and registered io_uring buffers"]
    fn fixed_reads_match_serial_and_recover_after_eof() -> io::Result<()> {
        compare_direct(true)
    }

    fn compare_direct(fixed: bool) -> io::Result<()> {
        use crate::packed_gpu::{ExpertInputs, PrefillExpert, PrefillUse};
        let path = std::env::temp_dir().join(format!("hayase-{fixed}-{}-gguf", std::process::id()));
        let mut file = File::create_new(&path)?;
        let names = ["gate", "up", "down"];
        let mut header = Vec::from(*b"GGUF");
        header.extend(3u32.to_le_bytes());
        header.extend(3u64.to_le_bytes());
        header.extend(0u64.to_le_bytes());
        for (index, name) in names.iter().enumerate() {
            header.extend((name.len() as u64).to_le_bytes());
            header.extend(name.as_bytes());
            header.extend(3u32.to_le_bytes());
            for n in [32u64, 32, 6] {
                header.extend(n.to_le_bytes());
            }
            header.extend(8u32.to_le_bytes());
            header.extend((index as u64 * 32 * 34 * 6).to_le_bytes());
        }
        header.resize(header.len().next_multiple_of(32), 0);
        file.write_all(&header)?;
        for block in 0..(3 * 6 * 32) {
            file.write_all(&[0, 0x20])?;
            let codes = std::array::from_fn::<u8, 32, _>(|j| ((block * 17 + j * 13) % 251) as u8);
            file.write_all(&codes)?;
        }
        file.sync_data()?;
        let model = Gguf::open(&path)?;
        std::fs::remove_file(&path)?;
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(3)
            .build()
            .map_err(io::Error::other)?;
        let indices = [191, 32, 0, 32, 8];
        let mut gathered = [0; 34 * 5];
        let mut reference = [0; 34 * 5];
        model.gather_rows("gate", &indices, &mut reference, None)?;
        model.gather_rows("gate", &indices, &mut gathered, Some(&pool))?;
        assert_eq!(reference, gathered);
        assert!(
            model
                .gather_rows("up", &[192], &mut gathered[..34], Some(&pool))
                .is_err()
        );
        assert!(
            model
                .gather_rows("up", &[0], &mut gathered, Some(&pool))
                .is_err()
        );
        use crate::packed_gpu::WarmPolicy;
        let run = |rows: usize, threads, preload, warm, warm_policy| -> io::Result<Vec<f32>> {
            let ring = fixed && threads == 12;
            let uses = (0..7 * rows as u32)
                .map(|i| PrefillUse {
                    token: i % rows as u32,
                    slot: (i % rows as u32) * 7 + i / rows as u32,
                    scale: 0.25,
                })
                .collect::<Vec<_>>();
            let groups = (0usize..7)
                .map(|i| {
                    let route = i.checked_sub(1);
                    let sources = names.map(|name| (name, (route.unwrap_or(0) * 32) as u64));
                    PrefillExpert {
                        expert: Expert {
                            sources,
                            routed: route.map(|id| (0, id)),
                            scale: 1.0,
                        },
                        uses: i * rows..(i + 1) * rows,
                    }
                })
                .collect::<Vec<_>>();
            let counts = [vec![6, 5, 4, 3, 2, 1]];
            let mut gpu = PackedMatvec::new(4096, 32, 32)?
                .with_expert_scratch(32, 4096, 7)?
                // The fixture needs only a few KiB. A percentage of the entire
                // unified RAM can exceed CUDA's free memory during file copies.
                .with_weight_cache_rounding(
                    &model,
                    vec![],
                    &[names],
                    crate::packed_gpu::RoutedCacheProfile {
                        counts: if preload { Some(&counts) } else { None },
                        warm,
                        warm_policy,
                        ..Default::default()
                    },
                    crate::packed_gpu::WeightCacheBudget {
                        limit: Some(1 << 20),
                        headroom: Some(256 << 20),
                        direct_threads: Some(threads),
                    },
                    |_| false,
                )?;
            assert_eq!(
                gpu.preloaded_experts(),
                if warm {
                    6
                } else if preload {
                    3
                } else {
                    0
                }
            );
            if warm {
                let available = match warm_policy {
                    WarmPolicy::Session => 6,
                    WarmPolicy::Independent => 5,
                    WarmPolicy::Standard => 3,
                };
                assert_eq!(gpu.routed.as_ref().unwrap().claimable_slots(0), available);
            }
            if ring {
                gpu.enable_fixed_reads()?;
                // Model a tight allocation: either no spare slots, or four
                // that must wrap without touching the fixed batch.
                let reader = gpu.direct.as_mut().unwrap();
                reader
                    .slots
                    .truncate(reader.batch_size + if preload { 0 } else { 4 });
                assert_eq!(reader.can_prefetch(), !preload);
            }
            gpu.enable_weight_copy_stream()?;
            gpu.set_fused_expert_gate_up(true);
            gpu.enable_resident_expert_batch(32)?;
            gpu.reserve_prefill(rows, 32, true)?;
            gpu.enable_profile()?;
            let pass = |gpu: &mut PackedMatvec| {
                gpu.sum_prefill_experts(
                    &model,
                    ExpertInputs::Host(&[0.125f32; 64][..rows * 32]),
                    &uses,
                    &groups,
                    None,
                    None,
                )
            };
            if (rows == 2 || ring) && threads == 12 && !preload {
                if !ring {
                    // Abandon a plan after dispatch, before any cache claims. A
                    // subsequent request must have all host buffers available.
                    let mut plan = groups.iter().map(|g| &g.expert).cycle().take(20);
                    gpu.start_direct_reads(&model, &mut plan)?;
                    let reader = gpu.direct.as_mut().unwrap();
                    assert_eq!(reader.pending.len(), reader.slots.len().min(12));
                    assert!(reader.slots[0][0].prepare(1).is_err());
                    // Extra capacity is for uploads, not speculative reads.
                    for row in &mut reader.slots[reader.pending.len()..] {
                        for slot in row {
                            slot.prepare(1)?;
                        }
                    }
                    reader.drain();
                    for slot in reader.slots.iter_mut().flatten() {
                        slot.prepare(1)?;
                    }
                    // Fail during setup, after only one of the three reads starts.
                    let mut invalid = groups[1].expert.sources;
                    invalid[1].0 = "unknown";
                    let shared = PrefillExpert {
                        expert: Expert {
                            sources: groups[0].expert.sources,
                            routed: None,
                            scale: 1.0,
                        },
                        uses: 0..2,
                    };
                    let bad = PrefillExpert {
                        expert: Expert {
                            sources: invalid,
                            routed: Some((0, 0)),
                            scale: 1.0,
                        },
                        uses: 2..4,
                    };
                    assert!(
                        gpu.sum_prefill_experts(
                            &model,
                            ExpertInputs::Host(&[0.125; 64]),
                            &uses,
                            &[shared, bad],
                            None,
                            None
                        )
                        .is_err()
                    );
                    assert!(gpu.direct.as_ref().unwrap().pending.is_empty());
                    gpu.direct.as_mut().unwrap().slots[0][0].prepare(1)?;
                }
                // Simulate a truncated shard. Gate and up reads may have
                // queued DMA before down reaches EOF. Retry with real data
                // to check that no partial slot was published or reused early.
                let short = File::options()
                    .read(true)
                    .write(true)
                    .create_new(true)
                    .custom_flags(libc::O_DIRECT)
                    .open(&path)?;
                std::fs::remove_file(&path)?;
                short.set_len(header.len() as u64 + 2 * 6 * 32 * 34)?;
                let full = std::mem::replace(
                    &mut Arc::get_mut(&mut gpu.direct.as_mut().unwrap().files).unwrap()[0],
                    short,
                );
                assert_eq!(
                    pass(&mut gpu).unwrap_err().kind(),
                    io::ErrorKind::UnexpectedEof
                );
                Arc::get_mut(&mut gpu.direct.as_mut().unwrap().files).unwrap()[0] = full;
                assert!((0..6).all(|id| !gpu.routed.as_ref().unwrap().is_resident(0, id)));
                gpu.take_profile();
            }
            if !ring && rows == 2 && !preload && threads >= 6 {
                let second = if threads == 6 { 2 } else { 3 };
                gpu.look_ahead(
                    &model,
                    &[groups[1].expert.clone(), groups[second].expert.clone()],
                )?;
                assert_eq!(gpu.predictions, 2);
            }
            let first = pass(&mut gpu)?;
            let stats = gpu.take_profile();
            let misses = if warm {
                0
            } else if preload {
                3
            } else {
                6
            };
            let ahead = if rows > 1 && threads > 1 && !(ring && preload) {
                misses
            } else {
                0
            };
            assert_eq!(stats.expert_read_ahead_hits, ahead as u64);
            assert_eq!(stats.expert_read_ahead_bytes, ahead * 3 * 32 * 34);
            assert_eq!(stats.weight_read_bytes, misses * 3 * 32 * 34 + 3 * 32 * 34);
            if ring {
                assert_eq!(stats.io_uring_reads, ((misses - ahead) * 3) as u64);
            }
            assert_eq!(
                stats.uploaded_experts_batched,
                if threads <= 3 || warm {
                    0
                } else if preload {
                    3
                } else {
                    6
                }
            );
            assert!(first.iter().any(|&x| x != 0.0));
            assert_eq!(first, pass(&mut gpu)?);
            Ok(first)
        };
        let reference = run(2, 1, false, false, WarmPolicy::Standard)?;
        if fixed {
            assert_eq!(reference, run(2, 12, false, false, WarmPolicy::Standard)?);
            assert_eq!(reference, run(2, 12, true, false, WarmPolicy::Standard)?);
            assert_eq!(
                reference[..32],
                run(1, 12, false, false, WarmPolicy::Standard)?
            );
            return Ok(());
        }
        assert_eq!(reference, run(2, 3, false, false, WarmPolicy::Standard)?);
        // Three batches of two misses must wrap and reuse the first two slots.
        assert_eq!(reference, run(2, 6, false, false, WarmPolicy::Standard)?);
        assert_eq!(reference, run(2, 12, false, false, WarmPolicy::Standard)?);
        assert_eq!(reference, run(2, 12, true, false, WarmPolicy::Standard)?);
        // Single-token reads stay on demand with both warm and empty caches.
        assert_eq!(
            reference[..32],
            run(1, 12, true, false, WarmPolicy::Standard)?
        );
        assert_eq!(
            reference[..32],
            run(1, 12, false, false, WarmPolicy::Standard)?
        );
        // Warm six slots in batches of one, four (partial tail), and six.
        for threads in [1, 3, 12, 18] {
            for policy in [
                WarmPolicy::Standard,
                WarmPolicy::Independent,
                WarmPolicy::Session,
            ] {
                assert_eq!(reference, run(2, threads, true, true, policy)?);
            }
        }
        Ok(())
    }
}
