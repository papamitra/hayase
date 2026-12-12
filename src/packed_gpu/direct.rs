//! Read the three matrices of a missing expert concurrently on GB10.
//! Bypass the page cache so a second copy does not compete with CUDA for RAM.
use super::{
    Claim, Expert, PackedMatvec,
    pipeline::{PinnedBuffer, Pipeline},
    resident::host_available,
};
use crate::{
    gguf::{Gguf, RowRead},
    profile::elapsed_ns,
};
use std::sync::mpsc;
use std::{
    fs::File,
    io,
    os::{
        fd::AsRawFd,
        unix::fs::{FileExt, OpenOptionsExt},
    },
    time::Instant,
};

const ALIGN: usize = 4096;

pub(super) struct DirectReader {
    files: Vec<File>,
    slots: Vec<[PinnedBuffer; 3]>,
    capacities: [usize; 3],
}

impl DirectReader {
    pub(super) fn bytes(&self) -> usize {
        self.slots.len() * self.capacities.iter().sum::<usize>()
    }

    pub(super) fn capacity(&self) -> usize {
        self.slots.len()
    }
}

fn read(files: &[File], part: &RowRead, buffer: &mut [u8]) -> io::Result<usize> {
    let prefix = part.offset as usize % ALIGN;
    let end = prefix + part.bytes;
    let start = buffer.as_ptr().align_offset(ALIGN);
    let target = &mut buffer[start..start + end.next_multiple_of(ALIGN)];
    // A final unaligned tensor may end exactly at EOF. Only its payload is needed.
    let count = loop {
        match files[part.shard].read_at(target, part.offset - prefix as u64) {
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            result => break result?,
        }
    };
    if count < end {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "short direct expert read",
        ));
    }
    Ok(start + prefix)
}

impl PackedMatvec {
    pub(super) fn enable_direct_expert_reads(
        &mut self,
        model: &Gguf,
        cache: Option<&super::RoutedWeights>,
    ) -> io::Result<()> {
        let cache = cache.ok_or_else(|| io::Error::other("direct reads require a routed cache"))?;
        // Reopen the same inodes. Changing the original open file description
        // would also force alignment on small, unrelated GGUF reads.
        let files = model
            .clone_shards()?
            .iter()
            .map(|f| {
                File::options()
                    .read(true)
                    .custom_flags(libc::O_DIRECT)
                    .open(format!("/proc/self/fd/{}", f.as_raw_fd()))
            })
            .collect::<io::Result<_>>()?;
        let capacities = cache.matrix_capacities().map(|n| n + 3 * ALIGN);
        let budget = host_available() / 16;
        let bytes = capacities.iter().sum::<usize>();
        let count = self
            .weight_read_threads()
            .div_ceil(3)
            .clamp(1, super::MAX_EXPERT_BATCH);
        let mut slots = Vec::new();
        for _ in 0..count.min(budget / bytes) {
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
            files,
            slots,
            capacities,
        });
        Ok(())
    }

    pub(super) fn flush_direct_preload(
        &mut self,
        model: &Gguf,
        pending: &mut Vec<(Expert<'_>, Claim)>,
    ) -> io::Result<()> {
        self.upload_direct_experts(
            model,
            pending.iter().map(|(expert, claim)| (expert, *claim)),
        )?;
        pending.clear();
        Ok(())
    }

    pub(super) fn upload_direct_experts<'a>(
        &mut self,
        model: &Gguf,
        batch: impl ExactSizeIterator<Item = (&'a Expert<'a>, Claim)>,
    ) -> io::Result<()> {
        let reader = self.direct.as_mut().expect("direct reads enabled");
        if batch.len() > reader.capacity() {
            return Err(io::Error::other("too many direct expert reads"));
        }
        let count = batch.len() * 3;
        let mut reads = Vec::with_capacity(count);
        let mut uploads = Vec::with_capacity(count);
        let mut separate = 0;
        let mut bytes = 0;
        let started = self.profile.is_some().then(Instant::now);
        let copy = self.pipeline.as_ref().and_then(Pipeline::copy_stream);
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
        let started = self.profile.is_some().then(Instant::now);
        let files = &reader.files;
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
        if let Some(pool) = pool {
            // All destinations are distinct. Queue each matrix as soon as the
            // read finishes. The compute stream still waits for all matrices.
            pool.in_place_scope(|scope| {
                let (tx, rx) = mpsc::channel();
                for (index, (part, mut target)) in reads.into_iter().enumerate() {
                    let tx = tx.clone();
                    scope.spawn(move |_| {
                        let result = read(files, &part, target.buffer());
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
                let offset = read(files, &part, target.buffer())?;
                submit(index, target, offset)?;
            }
        }
        if let (Some(p), Some(t)) = (&mut self.profile, started) {
            p.stats.weight_read_ns += elapsed_ns(t).saturating_sub(enqueue_ns);
            p.stats.weight_read_bytes += bytes;
            p.stats.weight_read_calls += count as u64;
            if pool.is_some() {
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
    use std::io::Write;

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
            let start = read(&files, &part, buf)?;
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
            read(&files, &part, slot.prepare(cap)?).unwrap_err().kind(),
            io::ErrorKind::UnexpectedEof
        );
        Ok(())
    }
    #[test]
    #[ignore = "requires CUDA and a filesystem supporting direct reads"]
    fn direct_expert_batch_matches_serial_misses_and_hits() -> io::Result<()> {
        use crate::packed_gpu::{ExpertInputs, PrefillExpert, PrefillUse};
        let path = std::env::temp_dir().join(format!("hayase-{}-gguf", std::process::id()));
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
        let uses = (0..7)
            .map(|slot| PrefillUse {
                token: 0,
                slot,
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
                    uses: i..i + 1,
                }
            })
            .collect::<Vec<_>>();
        use crate::packed_gpu::WarmPolicy;
        let run = |threads, preload, warm, warm_policy| -> io::Result<Vec<f32>> {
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
                let available = if warm_policy == WarmPolicy::Session {
                    6
                } else {
                    3
                };
                assert_eq!(gpu.routed.as_ref().unwrap().claimable_slots(0), available);
            }
            gpu.enable_weight_copy_stream()?;
            gpu.set_fused_expert_gate_up(true);
            gpu.enable_resident_expert_batch(32)?;
            gpu.reserve_prefill(1, 32, true)?;
            gpu.enable_profile()?;
            let pass = |gpu: &mut PackedMatvec| {
                gpu.sum_prefill_experts(
                    &model,
                    ExpertInputs::Host(&[0.125f32; 32]),
                    &uses,
                    &groups,
                    None::<fn(&mut [f32])>,
                    None,
                )
            };
            if threads == 12 && !preload {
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
                let full = std::mem::replace(&mut gpu.direct.as_mut().unwrap().files[0], short);
                assert_eq!(
                    pass(&mut gpu).unwrap_err().kind(),
                    io::ErrorKind::UnexpectedEof
                );
                gpu.direct.as_mut().unwrap().files[0] = full;
                assert!((0..6).all(|id| !gpu.routed.as_ref().unwrap().is_resident(0, id)));
                gpu.take_profile();
            }
            let first = pass(&mut gpu)?;
            let stats = gpu.take_profile();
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
        let reference = run(3, false, false, WarmPolicy::Standard)?;
        assert_eq!(reference, run(12, false, false, WarmPolicy::Standard)?);
        assert_eq!(reference, run(12, true, false, WarmPolicy::Standard)?);
        // Warm six slots in batches of one, four (partial tail), and six.
        for threads in [1, 3, 12, 18] {
            for policy in [
                WarmPolicy::Standard,
                WarmPolicy::Independent,
                WarmPolicy::Session,
            ] {
                assert_eq!(reference, run(threads, true, true, policy)?);
            }
        }
        Ok(())
    }
}
