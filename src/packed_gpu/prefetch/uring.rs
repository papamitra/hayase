//! One ring per expert reader. Only the worker owns the submission queue.
use std::{
    fs::File,
    io,
    mem::ManuallyDrop,
    os::{
        fd::AsRawFd,
        unix::fs::{FileExt, MetadataExt},
    },
    path::Path,
    sync::Arc,
};

use io_uring::{IoUring, opcode, types};

use super::{ReadStats, Request, read_streaming};
use crate::packed_gpu::aligned::{Alignment, Shards, reopen_direct};

// A direct prefill batch can contain two experts, each with three matrices.
const MAX_READS: usize = 6;
const RING_DEPTH: u32 = 8;

// One worker submits a batch of reads and drains it before the
// next batch. Only the speed estimate and probe counter span batches.
struct Balance {
    speed: [f64; 2],
    reads: u32,
}

impl Default for Balance {
    fn default() -> Self {
        Self {
            speed: [1.0; 2],
            reads: 0,
        }
    }
}

impl Balance {
    fn pick(&mut self, pending: [usize; 2]) -> usize {
        let cost = |d: usize| (pending[d] + 1) as f64 / self.speed[d];
        self.reads = self.reads.wrapping_add(1);
        // Above 3:1 even the third read can land on the same drive. Probe
        // more often until both drives can participate in a normal batch.
        let [a, b] = self.speed;
        let interval = if a > 3.0 * b || b > 3.0 * a { 4 } else { 32 };
        usize::from(cost(1) < cost(0)) ^ usize::from(self.reads.is_multiple_of(interval))
    }

    fn observe(&mut self, drive: usize, pending: usize, bytes: i32, elapsed: std::time::Duration) {
        if bytes > 0 {
            let rate = f64::from(bytes) * pending as f64 / (elapsed.as_secs_f64() * 1e6).max(1.);
            self.speed[drive] = 0.9 * self.speed[drive] + 0.1 * rate;
        }
    }
}

#[derive(Default)]
struct Batch {
    drives: [usize; MAX_READS],
    pending: [usize; 2],
    measured: [bool; MAX_READS],
}

impl Batch {
    fn select<'a>(
        &mut self,
        i: usize,
        shard: usize,
        files: &'a [File],
        mirrors: &'a [Option<File>],
        balance: &mut Balance,
    ) -> (usize, &'a File) {
        let mut source = (shard, &files[shard]);
        if let Some(Some(other)) = mirrors.get(shard) {
            self.measured[i] = true;
            self.drives[i] = balance.pick(self.pending);
            if self.drives[i] == 1 {
                source = (files.len() + shard, other);
            }
        }
        self.pending[self.drives[i]] += 1;
        source
    }
}

pub(in crate::packed_gpu) struct Reader {
    ring: IoUring,
    direct: Option<Arc<Shards>>,
    mirrors: Vec<Option<File>>,
    streaming: Vec<Option<File>>,
    disabled: bool,
    fixed: bool,
    sample: u8,
    balance: Balance,
}

// Reopen the inode, not a duplicated fd. RANDOM affects the open file
// description, so short reads must never share this setting.
fn random_file(file: &File) -> Option<File> {
    let other = File::open(format!("/proc/self/fd/{}", file.as_raw_fd())).ok()?;
    // SAFETY: the fd is live, and length zero covers the file through EOF.
    (unsafe { libc::posix_fadvise(other.as_raw_fd(), 0, 0, libc::POSIX_FADV_RANDOM) } == 0)
        .then_some(other)
}

// Linux UAPI cachestat_range and cachestat consist of 2 and 5 u64s.
// Both supported ABIs (x86_64 and aarch64) use syscall 451.
fn cache_sample(file: &File, part: &crate::gguf::RowRead) -> Option<[u64; 5]> {
    let range = [part.offset, part.bytes as u64];
    let mut info = [0u64; 5];
    // SAFETY: both arrays remain alive and exclusively owned during the call.
    let status = unsafe {
        libc::syscall(
            451,
            file.as_raw_fd(),
            range.as_ptr(),
            info.as_mut_ptr(),
            0u32,
        )
    };
    (status == 0).then_some(info)
}

// Sample the open descriptors before starting the worker. This detects
// common copy errors, but cannot establish byte identity outside the samples.
fn verify(source: &File, replica: &File) -> io::Result<()> {
    let a = source.metadata()?;
    let b = replica.metadata()?;
    if !b.is_file() || a.len() != b.len() || a.dev() == b.dev() {
        return Err(io::Error::other(
            "expected a same-size GGUF replica on another device",
        ));
    }
    verify_contents(source, replica, a.len())
}

fn verify_contents(source: &File, replica: &File, bytes: u64) -> io::Result<()> {
    const EDGE: u64 = 1 << 20;
    const BLOCK: u64 = 256 << 10;
    const SAMPLES: u64 = 32;
    let mut left = vec![0; EDGE as usize];
    let mut right = vec![0; left.len()];
    let mut compare = |offset: u64, len: u64| -> io::Result<()> {
        let n = len as usize;
        read_streaming(source, &mut left[..n], offset)?;
        read_streaming(replica, &mut right[..n], offset)?;
        if left[..n] != right[..n] {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "GGUF mirror contents differ",
            ));
        }
        Ok(())
    };

    // Avoid overlapping samples for small shards.
    if bytes <= 2 * EDGE + SAMPLES * BLOCK {
        for offset in (0..bytes).step_by(EDGE as usize) {
            compare(offset, EDGE.min(bytes - offset))?;
        }
        return Ok(());
    }

    compare(0, EDGE)?;
    compare(bytes - EDGE, EDGE)?;
    // Include both ends of the interior. Widen before multiplying for
    // large sparse files, then round down to the exact byte offset.
    let span = bytes - 2 * EDGE - BLOCK;
    for i in 0..SAMPLES {
        let delta = (u128::from(span) * u128::from(i) / u128::from(SAMPLES - 1)) as u64;
        compare(EDGE + delta, BLOCK)?;
    }
    Ok(())
}

impl Reader {
    // Duplicate only descriptors that passed both the content sample and
    // direct-I/O alignment checks. A missing replica stays on the primary.
    pub(super) fn preload_mirrors(&self) -> Vec<Option<File>> {
        if self.direct.is_none() {
            return Vec::new();
        }
        self.mirrors
            .iter()
            .map(|file| file.as_ref()?.try_clone().ok())
            .collect()
    }

    pub(in crate::packed_gpu) fn new(
        files: &[File],
        directory: Option<&Path>,
        direct: Option<Arc<Shards>>,
    ) -> io::Result<Self> {
        // Enable on the worker thread so it becomes the sole issuer.
        let (ring, disabled) = match IoUring::builder()
            .setup_single_issuer()
            .setup_defer_taskrun()
            .setup_r_disabled()
            .build(RING_DEPTH)
        {
            Ok(ring) => (ring, true),
            Err(_) => (
                IoUring::new(RING_DEPTH).map_err(|e| {
                    io::Error::new(e.kind(), format!("create expert io_uring: {e}"))
                })?,
                false,
            ),
        };
        let mut mirrors = Vec::new();
        if let Some(dir) = directory {
            for file in files {
                let path = std::fs::read_link(format!("/proc/self/fd/{}", file.as_raw_fd()))?;
                let name = path
                    .file_name()
                    .ok_or_else(|| io::Error::other("missing GGUF filename"))?;
                match File::open(dir.join(name)) {
                    Ok(replica) => {
                        verify(file, &replica)?;
                        mirrors.push(Some(replica));
                    }
                    Err(e) if e.kind() == io::ErrorKind::NotFound => mirrors.push(None),
                    Err(e) => return Err(e),
                }
            }
            if mirrors.iter().all(Option::is_none) {
                return Err(io::Error::other(
                    "no matching GGUF shards in --expert-mirror",
                ));
            }
        }
        if let Some(d) = &direct {
            if d.files.len() != files.len() {
                return Err(io::Error::other("invalid direct shard set"));
            }
            for (index, replica) in mirrors.iter_mut().enumerate() {
                if let Some(file) = replica {
                    let other = reopen_direct(file)?;
                    if Alignment::query(&other) != d.alignment[index] {
                        return Err(io::Error::other("direct mirror alignment mismatch"));
                    }
                    *file = other;
                }
            }
            let fds: Vec<_> = d
                .files
                .iter()
                .map(AsRawFd::as_raw_fd)
                .chain(
                    mirrors
                        .iter()
                        .map(|f| f.as_ref().map_or(-1, AsRawFd::as_raw_fd)),
                )
                .collect();
            let fixed = ring.submitter().register_files(&fds).is_ok();
            return Ok(Self {
                ring,
                direct,
                mirrors,
                streaming: vec![],
                disabled,
                fixed,
                sample: 0,
                balance: Balance::default(),
            });
        }
        let streaming: Vec<_> = files
            .iter()
            .map(random_file)
            .chain(mirrors.iter().map(|m| m.as_ref().and_then(random_file)))
            .collect();
        let fds: Vec<_> = files
            .iter()
            .map(AsRawFd::as_raw_fd)
            .chain(
                mirrors
                    .iter()
                    .chain(&streaming)
                    .map(|f| f.as_ref().map_or(-1, AsRawFd::as_raw_fd)),
            )
            .collect();
        let fixed = ring.submitter().register_files(&fds).is_ok();
        Ok(Self {
            direct,
            ring,
            mirrors,
            streaming,
            disabled,
            fixed,
            sample: 0,
            balance: Balance::default(),
        })
    }

    fn activate(&mut self) -> io::Result<()> {
        if self.disabled {
            if self.ring.submitter().register_enable_rings().is_err() {
                self.ring = IoUring::new(RING_DEPTH)?;
                self.fixed = false;
            }
            self.disabled = false;
        }
        Ok(())
    }

    // A transport error ends the worker. If we lose contact with the kernel
    // we cannot prove DMA has stopped, so never free or reuse that one slot.
    // Ordinary read errors arrive as CQEs and do not take this path.
    pub(super) fn read(
        &mut self,
        files: &[File],
        request: Request,
    ) -> io::Result<(Request, io::Result<()>, ReadStats)> {
        self.activate()?;
        if self.is_direct() {
            let [result] = self.read_direct([request])?;
            return Ok(result);
        }
        Self::validate(files, &request)?;
        let mut stats = ReadStats::default();
        let mut done = [0usize; 3];
        let request = ManuallyDrop::new(request);
        // Sample down for telemetry. Probe all three primary ranges before
        // balancing the misses, so cached pages stay useful.
        let down = request.reads[2].shard;
        let replica = self.mirrors.get(down).and_then(Option::as_ref);
        if request.profile {
            if self.sample == 0 {
                let part = &request.reads[2];
                if let Some(info) = cache_sample(&files[down], part) {
                    stats.cache_samples += 1;
                    stats.cached_pages += info[0];
                    stats.recent_evictions += info[4];
                }
                if let Some(info) = replica.and_then(|f| cache_sample(f, part)) {
                    stats.mirror_pages += info[0];
                }
            }
            self.sample = (self.sample + 1) % 64;
        }
        if !self.mirrors.is_empty() {
            self.batch(files, &request, &mut done, true, &mut stats)?;
        }
        self.batch(files, &request, &mut done, false, &mut stats)?;
        let mut request = ManuallyDrop::into_inner(request);
        let mut packed = request.memory.as_mut_slice();
        let mut result = Ok(());
        for (part, n) in request.reads.iter().zip(done) {
            let (target, tail) = packed.split_at_mut(part.bytes);
            packed = tail;
            if n < part.bytes {
                stats.fallback_bytes += part.bytes - n;
                result = files[part.shard].read_exact_at(&mut target[n..], part.offset + n as u64);
                if result.is_err() {
                    break;
                }
            }
        }
        Ok((request, result, stats))
    }

    pub(super) fn is_direct(&self) -> bool {
        self.direct.is_some()
    }

    fn validate(files: &[File], request: &Request) -> io::Result<()> {
        let mut space = request.memory.bytes();
        for part in &request.reads {
            if part.shard >= files.len()
                || part.bytes > space
                || part.bytes > u32::MAX as usize
                || part.offset.checked_add(part.bytes as u64).is_none()
            {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "invalid expert read range",
                ));
            }
            space -= part.bytes;
        }
        Ok(())
    }

    // Keep sector padding in each slot. DMA reads only the GGUF payload.
    // Complete the whole batch before releasing any of its memory.
    pub(super) fn read_direct<const N: usize>(
        &mut self,
        mut requests: [Request; N],
    ) -> io::Result<[(Request, io::Result<()>, ReadStats); N]> {
        const {
            assert!(N > 0 && N * 3 <= MAX_READS);
        }
        self.activate()?;
        let d = self.direct.as_ref().expect("direct shard set");
        let mut ranges = Vec::with_capacity(3 * N);
        let mut batch = Batch::default();
        let mut offsets = [[0; 3]; N];
        for (request, offsets) in requests.iter_mut().zip(&mut offsets) {
            Self::validate(&d.files, request)?;
            let mut cursor = 0;
            let memory = request.memory.as_mut_slice();
            for (i, part) in request.reads.iter().enumerate() {
                let range = d.alignment[part.shard].range(part, &mut memory[cursor..])?;
                let bytes = u32::try_from(range.bytes).map_err(io::Error::other)?;
                offsets[i] = cursor + range.skip;
                let ptr = memory.as_mut_ptr().wrapping_add(cursor + range.start);
                cursor += range.start + range.bytes;
                let (index, file) = batch.select(
                    ranges.len(),
                    part.shard,
                    &d.files,
                    &self.mirrors,
                    &mut self.balance,
                );
                let entry = if self.fixed {
                    opcode::Read::new(types::Fixed(index as u32), ptr, bytes)
                } else {
                    opcode::Read::new(types::Fd(file.as_raw_fd()), ptr, bytes)
                }
                .offset(range.offset)
                .build()
                .user_data(ranges.len() as u64);
                ranges.push((range, entry));
            }
        }
        let requests = ManuallyDrop::new(requests);
        for (_, entry) in &ranges {
            // SAFETY: ranges are disjoint, bounds checked and owned until
            // all completions arrive. On transport failure retain the slot.
            unsafe { self.ring.submission().push(entry) }
                .map_err(|_| io::Error::other("direct ring full"))?;
        }
        let mut results = [0; MAX_READS];
        batch.drain(&mut self.ring, &mut self.balance, &mut results, 3 * N)?;
        let mut requests = ManuallyDrop::into_inner(requests).into_iter();
        Ok(std::array::from_fn(|j| {
            let mut request = requests.next().expect("one result per request");
            let offsets = offsets[j];
            let ranges = &ranges[3 * j..3 * j + 3];
            let done = &mut results[3 * j..3 * j + 3];
            let mut stats = ReadStats {
                offsets: Some(offsets),
                reads: 3,
                fixed_reads: if self.fixed { 3 } else { 0 },
                ..Default::default()
            };
            for i in 0..3 {
                if batch.drives[3 * j + i] == 0 {
                    continue;
                }
                let range = &ranges[i].0;
                let part = &request.reads[i];
                if done[i] < 0 || range.checked_offset(done[i] as usize).is_err() {
                    // All CQEs are in. Retry each failed matrix on its primary,
                    // and stop scheduling new reads on this drive.
                    self.mirrors.clear();
                    let start = offsets[i] - range.skip + range.start;
                    let target = &mut request.memory.as_mut_slice()[start..start + range.bytes];
                    stats.fallback_bytes += part.bytes;
                    done[i] = match d.files[part.shard].read_at(target, range.offset) {
                        Ok(n) => n as i32,
                        Err(e) => return (request, Err(e), stats),
                    };
                } else {
                    stats.mirror_bytes += part.bytes;
                }
            }
            let result = ranges
                .iter()
                .zip(done.iter().copied())
                .try_for_each(|((range, _), n)| {
                    if n < 0 {
                        return Err(io::Error::from_raw_os_error(-n));
                    }
                    range.checked_offset(n as usize).map(|_| ())
                });
            (request, result, stats)
        }))
    }

    fn batch(
        &mut self,
        files: &[File],
        request: &ManuallyDrop<Request>,
        done: &mut [usize; 3],
        probe: bool,
        stats: &mut ReadStats,
    ) -> io::Result<()> {
        let mut count = 0;
        let mut offset = 0;
        let mut batch = Batch::default();
        let flags = if probe {
            libc::RWF_NOWAIT
        } else if request.streaming {
            libc::RWF_DONTCACHE
        } else {
            0
        };
        for (i, part) in request.reads.iter().enumerate() {
            let remaining = part.bytes - done[i];
            let start = offset + done[i];
            offset += part.bytes;
            if remaining == 0 {
                continue;
            }
            let (mut index, mut file) = if probe {
                (part.shard, &files[part.shard])
            } else {
                batch.select(i, part.shard, files, &self.mirrors, &mut self.balance)
            };
            if request.streaming
                && !probe
                && let Some(other) = &self.streaming[index]
            {
                file = other;
                index += self.streaming.len();
            }
            let ptr = request.memory.address.cast::<u8>().wrapping_add(start);
            let entry = if self.fixed {
                stats.fixed_reads += 1;
                opcode::Read::new(types::Fixed(index as u32), ptr, remaining as u32)
            } else {
                opcode::Read::new(types::Fd(file.as_raw_fd()), ptr, remaining as u32)
            }
            .offset(part.offset + done[i] as u64)
            .rw_flags(flags)
            .build()
            .user_data(i as u64);
            // SAFETY: start..start+remaining are disjoint subranges of the
            // checked slot. The worker retains the files and pinned allocation
            // until all CQEs arrive. No host slice or GPU copy overlaps them.
            unsafe { self.ring.submission().push(&entry) }
                .map_err(|_| io::Error::other("expert ring full"))?;
            count += 1;
        }
        stats.reads += count as u64;
        let mut completed = [0; 3];
        batch.drain(&mut self.ring, &mut self.balance, &mut completed, count)?;
        for (i, n) in completed.into_iter().enumerate() {
            let n = n.max(0) as usize;
            done[i] += n;
            if probe {
                stats.nowait_bytes += n;
            }
            if batch.drives[i] == 1 {
                stats.mirror_bytes += n;
                if done[i] < request.reads[i].bytes {
                    self.mirrors.clear();
                }
            }
        }
        Ok(())
    }
}

impl Batch {
    fn drain(
        &mut self,
        ring: &mut IoUring,
        balance: &mut Balance,
        done: &mut [i32],
        mut count: usize,
    ) -> io::Result<()> {
        let start = self.measured.contains(&true).then(std::time::Instant::now);
        while count != 0 {
            match ring.submit_and_wait(1) {
                Err(e) if e.kind() == io::ErrorKind::Interrupted => (),
                Err(e) => return Err(e),
                Ok(_) => (),
            }
            for cqe in ring.completion() {
                count -= 1;
                let i = cqe.user_data() as usize;
                done[i] = cqe.result();
                if let Some(start) = start {
                    let drive = self.drives[i];
                    if self.measured[i] {
                        balance.observe(drive, self.pending[drive], done[i], start.elapsed());
                    }
                    self.pending[drive] -= 1;
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::RowRead;
    use crate::packed_gpu::pipeline::PinnedMemory;
    fn file(label: &str, data: &[u8]) -> io::Result<File> {
        let path = std::env::temp_dir().join(format!("hayase-ring-{}-{label}", std::process::id()));
        let f = File::options()
            .create_new(true)
            .write(true)
            .read(true)
            .open(&path)?;
        std::fs::remove_file(path)?;
        f.write_all_at(data, 0)?;
        Ok(f)
    }

    #[test]
    fn mirror_samples_cover_edges_and_spaced_blocks() -> io::Result<()> {
        let a = file("sample-a", &[])?;
        let b = file("sample-b", &[])?;
        let mib = 1 << 20;
        let block = mib / 4;
        // Exactly one MiB between consecutive sample starts.
        let len = 33 * mib + block;
        a.set_len(len)?;
        b.set_len(len)?;
        for offset in [0, mib, 17 * mib + block - 1, 32 * mib, len - 1] {
            b.write_all_at(b"x", offset)?;
            assert_eq!(
                verify_contents(&a, &b, len).unwrap_err().kind(),
                io::ErrorKind::InvalidData
            );
            b.write_all_at(&[0], offset)?;
        }
        // The same byte is skipped in a large shard but checked in a small one.
        b.write_all_at(b"x", mib + block)?;
        verify_contents(&a, &b, len)?;
        assert_eq!(
            verify_contents(&a, &b, 2 * mib + 1).unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
        Ok(())
    }

    #[test]
    fn verify_rejects_different_bytes_and_truncation() -> io::Result<()> {
        let a = file("a", b"abcdef")?;
        let b = file("b", b"abcdef")?;
        verify_contents(&a, &b, 6)?;
        b.write_all_at(b"x", 5)?;
        assert_eq!(
            verify_contents(&a, &b, 6).unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
        b.set_len(4)?;
        assert_eq!(
            verify_contents(&a, &b, 6).unwrap_err().kind(),
            io::ErrorKind::UnexpectedEof
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires HIP and io_uring"]
    fn short_reads_recover_before_slot_reuse() -> io::Result<()> {
        let data = (0..16384).map(|i| (i % 251) as u8).collect::<Vec<_>>();
        let files = [file("source", &data)?];
        let mut reader = Reader::new(&files, None, None)?;
        // Force a partial replica read after one prefix has already arrived.
        reader.activate()?;
        reader.fixed = false; // inject a replacement outside the registered table
        reader.balance.speed = [1., 4.];
        reader.mirrors.push(Some(file("partial", &data[..9010])?));
        let req = ManuallyDrop::new(Request {
            slot: 0,
            memory: PinnedMemory::new(3000)?,
            reads: [3, 4099, 9001].map(|offset| RowRead {
                shard: 0,
                offset,
                bytes: 1000,
            }),
            route: (0, 0),
            profile: true,
            parallel: None,
            streaming: false,
        });
        let mut done = [0, 0, 3];
        let mut stats = ReadStats::default();
        reader.batch(&files, &req, &mut done, false, &mut stats)?;
        assert_eq!(done, [1000, 1000, 9]);
        assert_eq!(stats.mirror_bytes, 2006);
        assert!(reader.mirrors.is_empty());
        let mut req = ManuallyDrop::into_inner(req);
        req.reads[2].offset = 16380;
        let (mut req, result, stats) = reader.read(&files, req)?;
        assert_eq!(result.unwrap_err().kind(), io::ErrorKind::UnexpectedEof);
        assert_eq!(stats.fallback_bytes, 996);
        req.reads[2].offset = 9001;
        req.streaming = true;
        let (mut req, result, stats) = reader.read(&files, req)?;
        result?;
        assert_eq!(stats.reads, 3);
        for (i, start) in [3, 4099, 9001].into_iter().enumerate() {
            assert_eq!(
                &req.memory.as_mut_slice()[i * 1000..][..1000],
                &data[start..start + 1000]
            );
        }
        Ok(())
    }
    #[test]
    #[ignore = "requires HIP and io_uring"]
    fn paired_reads_preserve_slots_and_independent_errors() -> io::Result<()> {
        let data: Vec<_> = (0..32768).map(|i| (i % 251) as u8).collect();
        let files = [file("direct-pair", &data)?];
        let shards = Arc::new(Shards {
            files: vec![reopen_direct(&files[0])?],
            alignment: vec![Alignment::query(&files[0])],
            extra: 12288,
        });
        let mut reader = Reader::new(&files, None, Some(shards))?;
        let make = |slot: usize| -> io::Result<Request> {
            Ok(Request {
                slot,
                memory: PinnedMemory::new(65536)?,
                reads: [17, 8203, 16399].map(|offset| RowRead {
                    shard: 0,
                    offset: offset + slot as u64 * 211,
                    bytes: 4096,
                }),
                route: (1, slot),
                profile: true,
                parallel: None,
                streaming: true,
            })
        };
        for (i, (mut request, result, stats)) in reader
            .read_direct([make(0)?, make(1)?])?
            .into_iter()
            .enumerate()
        {
            result?;
            assert_eq!(request.slot, i);
            assert_eq!(stats.reads, 3);
            for (part, start) in request.reads.iter().zip(stats.offsets.unwrap()) {
                let pos = part.offset as usize;
                assert_eq!(
                    &request.memory.as_mut_slice()[start..start + part.bytes],
                    &data[pos..pos + part.bytes]
                );
            }
        }
        let mut short = make(1)?;
        short.reads[2].offset = data.len() as u64;
        let [(_, first, _), (_, second, _)] = reader.read_direct([make(0)?, short])?;
        first?;
        assert!(second.is_err());
        Ok(())
    }

    #[test]
    #[ignore = "requires HIP and io_uring"]
    fn direct_mirror_retries_short_reads_and_disables_replica() -> io::Result<()> {
        let data: Vec<_> = (0..32768).map(|i| (i % 251) as u8).collect();
        let files = [file("primary-direct", &data)?];
        let alignment = Alignment::query(&files[0]);
        let d = Arc::new(Shards {
            files: vec![reopen_direct(&files[0])?],
            alignment: vec![alignment],
            extra: 12288,
        });
        let mut reader = Reader::new(&files, None, Some(d.clone()))?;
        reader.activate()?;
        // Inject a descriptor without changing the registered table.
        reader.fixed = false;
        let other = file("mirror-direct", &data)?;
        reader.mirrors.push(Some(reopen_direct(&other)?));
        let mirrors = reader.preload_mirrors();
        let mut scratch = vec![0; 16384];
        let mut request = Request {
            slot: 0,
            memory: PinnedMemory::new(65536)?,
            reads: [15, 8195, 16391].map(|offset| RowRead {
                shard: 0,
                offset,
                bytes: 4096,
            }),
            route: (0, 1),
            profile: true,
            parallel: None,
            streaming: false,
        };
        for pass in 0..3 {
            reader.balance.speed = [1., 4.];
            reader.balance.reads = 0; // Force all three replica reads even on the retry pass.
            if pass == 1 {
                other.set_len(4096)?;
            }
            // The copied host cache also uses these descriptors at startup.
            // A short mirror read must not leave a partial row in scratch.
            scratch.fill(0);
            let start = d.preload(&request.reads[0], &mut scratch, mirrors[0].as_ref())?;
            assert_eq!(&scratch[start..start + 4096], &data[15..4111]);
            request.memory.as_mut_slice().fill(0);
            let (next, result, stats) = reader.read(&files, request)?;
            result?;
            request = next;
            assert_eq!(stats.mirror_bytes, if pass == 0 { 12288 } else { 0 });
            assert_eq!(stats.fallback_bytes, if pass == 1 { 12288 } else { 0 });
            assert_eq!(!reader.mirrors.is_empty(), pass == 0);
            for (part, start) in request.reads.iter().zip(stats.offsets.unwrap()) {
                let pos = part.offset as usize;
                assert_eq!(
                    &request.memory.as_mut_slice()[start..start + 4096],
                    &data[pos..pos + 4096]
                );
            }
        }
        Ok(())
    }

    #[test]
    fn balances_load_and_probes_after_contention() {
        let mut b = Balance::default();
        assert_eq!(b.pick([0, 0]), 0);
        assert_eq!(b.pick([1, 0]), 1);
        b.speed = [2., 1.];
        for _ in 3..32 {
            assert_eq!(b.pick([0, 0]), 0);
        }
        assert_eq!(b.pick([0, 0]), 1);
        for fast in 0..2 {
            b.speed = [1., 1.];
            b.observe(fast, 2, 10000, std::time::Duration::from_micros(100));
            for _ in 0..3 {
                assert_eq!(b.pick([0, 0]), fast);
            }
            assert_eq!(b.pick([0, 0]), 1 - fast);
            b.observe(1 - fast, 1, 100000, std::time::Duration::from_micros(100));
            assert_eq!(b.pick([0, 0]), 1 - fast);
            b.reads = 0;
        }
    }
}
