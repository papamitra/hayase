use std::{
    collections::VecDeque,
    ffi::c_void,
    fs::File,
    io,
    os::unix::fs::FileExt,
    sync::{
        Arc,
        mpsc::{self, Receiver, SyncSender},
    },
    thread::{self, JoinHandle},
    time::Instant,
};

use crate::{gguf::RowRead, profile::elapsed_ns};

use super::{
    Event, check, ds_gpu_event_query, ds_gpu_event_wait, ds_gpu_upload_expert,
    ds_gpu_wait_for_weight_copy, pipeline::PinnedMemory,
};

#[cfg(feature = "hip")]
pub(super) mod uring;

pub(super) enum Backend {
    Threads,
    #[cfg(feature = "hip")]
    Ring(Box<uring::Reader>),
}

#[derive(Default)]
pub(super) struct ReadStats {
    #[cfg(feature = "hip")]
    offsets: Option<[usize; 3]>,
    pub(super) fixed_reads: u64,
    pub(super) cache_samples: u64,
    pub(super) cached_pages: u64,
    pub(super) recent_evictions: u64,
    pub(super) mirror_pages: u64,
    pub(super) reads: u64,
    pub(super) nowait_bytes: usize,
    pub(super) mirror_bytes: usize,
    pub(super) fallback_bytes: usize,
}

const DEFAULT_PENDING: usize = 2;
// Keep the existing six slots for outstanding DMA when extending the read queue.
const DMA_SLOTS: usize = 6;
const WIDE_PENDING: usize = 32;
const SLOT_COUNT: usize = DEFAULT_PENDING + 1;

// O_DIRECT bypasses the page cache even for medium prompts, so a longer
// queue can feed both drives without evicting cached pages.
#[cfg(feature = "hip")]
pub(super) const DIRECT_PREFILL_ROWS: usize = 128;

// Partial allocations shorten lookahead but leave room for two decode reads.
fn pending_limit(slots: usize, streaming: bool) -> usize {
    if streaming {
        slots
            .saturating_sub(DMA_SLOTS)
            .clamp(DEFAULT_PENDING, WIDE_PENDING)
    } else {
        DEFAULT_PENDING
    }
}

#[test]
fn read_ahead_preserves_decode_and_dma_headroom() {
    for (slots, reads) in [(3, 2), (8, 2), (9, 3), (24, 18), (38, 32), (64, 32)] {
        assert_eq!(pending_limit(slots, false), 2);
        assert_eq!(pending_limit(slots, true), reads);
    }
}

struct Request {
    slot: usize,
    memory: PinnedMemory,
    reads: [RowRead; 3],
    route: (usize, usize),
    profile: bool,
    parallel: Option<Arc<rayon::ThreadPool>>,
    streaming: bool,
}

struct Response {
    slot: usize,
    memory: PinnedMemory,
    read: io::Result<u64>,
    stats: ReadStats,
    route: (usize, usize),
    sizes: [usize; 3],
}

pub(super) struct ReadyExpert {
    pub(super) slot: usize,
    pub(super) route: (usize, usize),
    pub(super) sizes: [usize; 3],
    pub(super) read_ns: u64,
    pub(super) stats: ReadStats,
}

#[derive(Clone, Copy)]
pub(super) struct PrefetchedUpload {
    pub(super) slot: usize,
    pub(super) separate: bool,
}

struct Slot {
    #[cfg(feature = "hip")]
    offsets: Option<[usize; 3]>,
    memory: Option<PinnedMemory>,
    done: [Event; 3],
    transferring: bool,
}

impl Slot {
    fn new(bytes: usize) -> io::Result<Self> {
        Ok(Self {
            #[cfg(feature = "hip")]
            offsets: None,
            memory: Some(PinnedMemory::new(bytes)?),
            done: [Event::new()?, Event::new()?, Event::new()?],
            transferring: false,
        })
    }

    fn wait(&mut self) -> io::Result<()> {
        if self.transferring {
            check("wait for expert read-ahead buffer", unsafe {
                ds_gpu_event_wait(self.done[2].0)
            })?;
            self.transferring = false;
        }
        Ok(())
    }

    fn ready(&mut self) -> io::Result<bool> {
        if self.transferring {
            let mut ready = false;
            check("check expert read-ahead buffer", unsafe {
                ds_gpu_event_query(self.done[2].0, &mut ready)
            })?;
            self.transferring = !ready;
        }
        Ok(!self.transferring)
    }
}

impl Drop for Slot {
    fn drop(&mut self) {
        let _ = self.wait();
    }
}

pub(super) struct Prefetcher {
    predicting: bool,
    requests: Option<SyncSender<Request>>,
    responses: Receiver<io::Result<Response>>,
    pub(super) io_uring: bool,
    #[cfg(feature = "hip")]
    pub(super) preload_mirrors: Vec<Option<File>>,
    pub(super) pressure: Option<super::pressure::Pressure>,
    worker: Option<JoinHandle<()>>,
    slots: Vec<Slot>,
    head: usize,
    pending: VecDeque<(usize, usize)>,
    slot_bytes: usize,
}

impl Prefetcher {
    pub(super) fn new(files: Vec<File>, slot_bytes: usize, backend: Backend) -> io::Result<Self> {
        let io_uring = !matches!(backend, Backend::Threads);
        let slots = (0..SLOT_COUNT)
            .map(|_| Slot::new(slot_bytes))
            .collect::<io::Result<Vec<_>>>()?;
        let (send, receive) = mpsc::sync_channel(WIDE_PENDING);
        let (done, responses) = mpsc::channel();
        #[cfg(feature = "hip")]
        let preload_mirrors = match &backend {
            Backend::Ring(reader) => reader.preload_mirrors(),
            Backend::Threads => Vec::new(),
        };
        let worker = thread::Builder::new()
            .name("hayase-expert-read".into())
            .spawn(move || run_reader(&files, receive, done, backend))?;
        Ok(Self {
            requests: Some(send),
            responses,
            io_uring,
            #[cfg(feature = "hip")]
            preload_mirrors,
            pressure: if io_uring {
                super::pressure::Pressure::new()
            } else {
                None
            },
            worker: Some(worker),
            slots,
            predicting: false,
            head: 0,
            pending: VecDeque::with_capacity(WIDE_PENDING),
            slot_bytes,
        })
    }

    pub(super) fn bytes(&self) -> usize {
        self.slot_bytes * self.slots.len()
    }

    #[cfg(feature = "hip")]
    pub(super) fn extend_for_dma(&mut self, budget: usize, wide: bool) {
        // Leave space for DMA to retain completed reads on wrap.
        let target = DMA_SLOTS + if wide { WIDE_PENDING } else { DEFAULT_PENDING };
        let extra = (budget / self.slot_bytes).min(target.saturating_sub(self.slots.len()));
        for _ in 0..extra {
            let Ok(slot) = Slot::new(self.slot_bytes) else {
                break;
            };
            self.slots.push(slot);
        }
    }

    pub(super) fn memory_fits(slot_bytes: usize, host_budget: usize) -> bool {
        slot_bytes > 0 && slot_bytes <= host_budget / SLOT_COUNT
    }

    pub(super) fn mark_predicted(&mut self) -> usize {
        self.predicting = !self.pending.is_empty();
        self.pending.len()
    }

    pub(super) fn predictions_to_drop(&mut self, misses: &[super::Expert<'_>]) -> usize {
        if !std::mem::take(&mut self.predicting) {
            return 0;
        }
        // Only keep an ordered suffix that will be consumed in order.
        let mut demand = misses.iter().rev();
        for (i, route) in self.pending.iter().enumerate().rev() {
            if !demand.any(|e| e.routed == Some(*route)) {
                return i + 1;
            }
        }
        0
    }
    pub(super) fn next_route(&self) -> Option<(usize, usize)> {
        self.pending.front().copied()
    }

    pub(super) fn last_route(&self) -> Option<(usize, usize)> {
        self.pending.back().copied()
    }

    pub(super) fn has_route(&self, route: (usize, usize)) -> bool {
        self.pending.contains(&route)
    }

    pub(super) fn queue_full(&self, streaming: bool) -> bool {
        self.pending.len() >= pending_limit(self.slots.len(), streaming)
            || (!self.pending.is_empty() && self.pressure.as_ref().is_some_and(|p| p.limited))
    }

    // A slot can still be feeding GPU DMA after its request has completed.
    pub(super) fn start(
        &mut self,
        route: (usize, usize),
        reads: [RowRead; 3],
        profile: bool,
        parallel: Option<Arc<rayon::ThreadPool>>,
        streaming: bool,
    ) -> io::Result<bool> {
        if self.queue_full(streaming)
            || reads.iter().map(|part| part.bytes).sum::<usize>() > self.slot_bytes
        {
            return Err(io::Error::other("invalid expert read-ahead request"));
        }
        let slot = self.head;
        let buffer = &mut self.slots[slot];
        if buffer.memory.is_none() || !buffer.ready()? {
            return Ok(false);
        }
        let memory = buffer
            .memory
            .take()
            .ok_or_else(|| io::Error::other("read-ahead slot is occupied"))?;
        let request = Request {
            slot,
            memory,
            reads,
            route,
            profile,
            parallel,
            streaming,
        };
        if let Err(failed) = self
            .requests
            .as_ref()
            .expect("reader until drop")
            .send(request)
        {
            buffer.memory = Some(failed.0.memory);
            return Err(io::Error::other("expert read-ahead worker stopped"));
        }
        self.head = (self.head + 1) % self.slots.len();
        self.pending.push_back(route);
        Ok(true)
    }

    pub(super) fn finish(&mut self) -> io::Result<Option<ReadyExpert>> {
        let Some(expected) = self.pending.pop_front() else {
            return Ok(None);
        };
        let response = self
            .responses
            .recv()
            .map_err(|_| io::Error::other("expert read-ahead worker stopped"))??;
        #[cfg(feature = "hip")]
        {
            self.slots[response.slot].offsets = response.stats.offsets;
        }
        self.slots[response.slot].memory = Some(response.memory);
        if expected != response.route {
            return Err(io::Error::other(
                "expert read-ahead returned an out-of-order result",
            ));
        }
        response.read.map(|read_ns| {
            Some(ReadyExpert {
                slot: response.slot,
                route: response.route,
                sizes: response.sizes,
                read_ns,
                stats: response.stats,
            })
        })
    }

    pub(super) fn upload(
        &mut self,
        index: usize,
        destinations: [*mut c_void; 3],
        sizes: [usize; 3],
        stream: Option<*mut c_void>,
    ) -> io::Result<()> {
        let slot = &mut self.slots[index];
        let memory = slot
            .memory
            .as_ref()
            .ok_or_else(|| io::Error::other("missing prefetched expert data"))?;
        let events = slot.done.each_ref().map(|event| event.0);
        #[cfg(feature = "hip")]
        if let Some(offsets) = slot.offsets {
            let sources =
                offsets.map(|offset| memory.address.wrapping_byte_add(offset).cast_const());
            check("upload direct expert", unsafe {
                super::host_experts::ds_gpu_upload_file_expert(
                    sources.as_ptr(),
                    destinations.as_ptr(),
                    sizes.as_ptr(),
                    stream.unwrap_or(std::ptr::null_mut()),
                    events.as_ptr(),
                )
            })?;
            slot.transferring = true;
            return Ok(());
        }
        check("upload prefetched expert", unsafe {
            ds_gpu_upload_expert(
                memory.address,
                destinations.as_ptr(),
                sizes.as_ptr(),
                stream.unwrap_or(std::ptr::null_mut()),
                events.as_ptr(),
            )
        })?;
        slot.transferring = true;
        Ok(())
    }

    pub(super) fn wait_part(&self, upload: PrefetchedUpload, matrix: usize) -> io::Result<()> {
        if upload.separate {
            check("wait for prefetched expert matrix", unsafe {
                ds_gpu_wait_for_weight_copy(self.slots[upload.slot].done[matrix].0)
            })?;
        }
        Ok(())
    }

    pub(super) fn wait_for_upload(&mut self, upload: PrefetchedUpload) -> io::Result<()> {
        self.slots[upload.slot].wait()
    }
}

impl Drop for Prefetcher {
    fn drop(&mut self) {
        self.requests.take();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

fn run_reader(
    files: &[File],
    requests: Receiver<Request>,
    responses: mpsc::Sender<io::Result<Response>>,
    mut backend: Backend,
) {
    while let Ok(mut request) = requests.recv() {
        let started = request.profile.then(Instant::now);
        let reply = |request: Request, read: io::Result<()>, stats, ns| {
            responses
                .send(Ok(Response {
                    slot: request.slot,
                    memory: request.memory,
                    read: read.map(|()| ns),
                    route: request.route,
                    sizes: request.reads.each_ref().map(|part| part.bytes),
                    stats,
                }))
                .is_ok()
        };
        // Only take work already queued. Decode never waits for a partner.
        #[cfg(feature = "hip")]
        if request.streaming
            && let Backend::Ring(reader) = &mut backend
            && reader.is_direct()
            && let Ok(next) = requests.try_recv()
        {
            match reader.read_direct([request, next]) {
                Ok(results) => {
                    // The per-expert read times are summed by the profiler.
                    // Account for this shared interval only once.
                    let ns = started.map_or(0, elapsed_ns) / 2;
                    for (req, read, stats) in results {
                        if !reply(req, read, stats, ns) {
                            return;
                        }
                    }
                }
                Err(e) => {
                    let _ = responses.send(Err(e));
                    return;
                }
            }
            continue;
        }
        let (request, read, stats) = match &mut backend {
            Backend::Threads => {
                let read = read_expert(
                    files,
                    &request.reads,
                    request.memory.as_mut_slice(),
                    request.parallel.as_deref(),
                    request.streaming,
                );
                (request, read, ReadStats::default())
            }
            #[cfg(feature = "hip")]
            Backend::Ring(reader) => match reader.read(files, request) {
                Ok(result) => result,
                Err(e) => {
                    let _ = responses.send(Err(e));
                    break;
                }
            },
        };
        if !reply(request, read, stats, started.map_or(0, elapsed_ns)) {
            break;
        }
    }
}

fn read_expert(
    files: &[File],
    [gate, up, down]: &[RowRead; 3],
    packed: &mut [u8],
    parallel: Option<&rayon::ThreadPool>,
    streaming: bool,
) -> io::Result<()> {
    let (gate_target, rest) = packed.split_at_mut(gate.bytes);
    let (up_target, rest) = rest.split_at_mut(up.bytes);
    let down_target = &mut rest[..down.bytes];
    let read = |part: &RowRead, target: &mut [u8]| {
        let file = &files[part.shard];
        if streaming {
            read_streaming(file, target, part.offset)
        } else {
            file.read_exact_at(target, part.offset)
        }
    };
    if let Some(pool) = parallel {
        let (gate, (up, down)) = pool.install(|| {
            rayon::join(
                || read(gate, gate_target),
                || rayon::join(|| read(up, up_target), || read(down, down_target)),
            )
        });
        return gate.and(up).and(down);
    }
    read(gate, gate_target)?;
    read(up, up_target)?;
    read(down, down_target)
}

// Hint that newly read pages can be dropped without evicting existing hits.
// Older kernels and some filesystems reject the hint. Complete any short
// read through the same portable path used when the hint is unavailable.
pub(super) fn read_streaming(file: &File, target: &mut [u8], offset: u64) -> io::Result<()> {
    use std::os::fd::AsRawFd;
    let position = libc::off_t::try_from(offset).map_err(io::Error::other)?;
    let buf = libc::iovec {
        iov_base: target.as_mut_ptr().cast(),
        iov_len: target.len(),
    };
    // SAFETY: the borrowed file and exclusive output slice live until return.
    let n = unsafe { libc::preadv2(file.as_raw_fd(), &buf, 1, position, libc::RWF_DONTCACHE) };
    let done = usize::try_from(n).unwrap_or(0);
    file.read_exact_at(&mut target[done..], offset + done as u64)
}

#[test]
fn streaming_read_preserves_unaligned_bytes_and_reports_eof() -> io::Result<()> {
    use std::io::Write;
    let path = std::env::temp_dir().join(format!("hayase-read-{}", std::process::id()));
    let mut file = File::options()
        .create_new(true)
        .read(true)
        .write(true)
        .open(&path)?;
    std::fs::remove_file(path)?;
    let data = (0..17000).map(|i| (i % 251) as u8).collect::<Vec<_>>();
    file.write_all(&data)?;
    let mut out = vec![0; 12000];
    read_streaming(&file, &mut out, 111)?;
    assert_eq!(out, &data[111..12111]);
    assert_eq!(
        read_streaming(&file, &mut out, 5001).unwrap_err().kind(),
        io::ErrorKind::UnexpectedEof
    );
    Ok(())
}

#[cfg(feature = "hip")]
#[test]
#[ignore = "requires the configured GPU"]
fn wide_prefill_wraps_and_returns_to_decode_depth() -> io::Result<()> {
    let path = std::env::temp_dir().join(format!("hayase-lookahead-{}", std::process::id()));
    let file = File::options()
        .create_new(true)
        .read(true)
        .write(true)
        .open(&path)?;
    std::fs::remove_file(path)?;
    let data: Vec<u8> = (0..240).collect();
    file.write_all_at(&data, 0)?;
    let files = vec![file];
    let backend = Backend::Ring(Box::new(uring::Reader::new(&files, None, None)?));
    let mut reader = Prefetcher::new(files, 4096, backend)?;
    reader.extend_for_dma(38 * 4096, true);
    reader.pressure = None;
    let mut id = 0;
    for (streaming, depth) in [(true, 32), (false, 2), (true, 32), (false, 2)] {
        for i in id..id + depth {
            let reads = [0, 1, 2].map(|k| RowRead {
                shard: 0,
                offset: (3 * i + k) as u64,
                bytes: 1,
            });
            assert!(!reader.queue_full(streaming));
            assert!(reader.start((0, i), reads, false, None, streaming)?);
        }
        assert!(reader.queue_full(streaming));
        for i in id..id + depth {
            let item = reader.finish()?.unwrap();
            assert_eq!(item.route, (0, i));
            let bytes = reader.slots[item.slot]
                .memory
                .as_mut()
                .unwrap()
                .as_mut_slice();
            assert_eq!(&bytes[..3], &data[3 * i..3 * i + 3]);
        }
        id += depth;
        assert!(reader.finish()?.is_none());
    }
    Ok(())
}
