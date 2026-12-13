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

const MAX_PENDING: usize = 2;
const SLOT_COUNT: usize = MAX_PENDING + 1;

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
        let (send, receive) = mpsc::sync_channel(MAX_PENDING);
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
            head: 0,
            pending: VecDeque::with_capacity(MAX_PENDING),
            slot_bytes,
        })
    }

    pub(super) fn bytes(&self) -> usize {
        self.slot_bytes * self.slots.len()
    }

    #[cfg(feature = "hip")]
    pub(super) fn extend_for_dma(&mut self, budget: usize) {
        // The read queue remains two experts deep. Additional slots let
        // DMA retain completed reads without forcing buffered I/O on wrap.
        let extra = (budget / self.slot_bytes).min(8 - self.slots.len());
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

    pub(super) fn next_route(&self) -> Option<(usize, usize)> {
        self.pending.front().copied()
    }

    pub(super) fn last_route(&self) -> Option<(usize, usize)> {
        self.pending.back().copied()
    }

    pub(super) fn has_route(&self, route: (usize, usize)) -> bool {
        self.pending.contains(&route)
    }

    pub(super) fn queue_full(&self) -> bool {
        self.pending.len() == MAX_PENDING
            || (!self.pending.is_empty() && self.pressure.as_ref().is_some_and(|p| p.limited))
    }

    // Keep two reads queued while a third slot can still be feeding GPU DMA.
    pub(super) fn start(
        &mut self,
        route: (usize, usize),
        reads: [RowRead; 3],
        profile: bool,
        parallel: Option<Arc<rayon::ThreadPool>>,
        streaming: bool,
    ) -> io::Result<bool> {
        if self.queue_full() || reads.iter().map(|part| part.bytes).sum::<usize>() > self.slot_bytes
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
        let sizes = request.reads.each_ref().map(|part| part.bytes);
        let (slot, route) = (request.slot, request.route);
        let (memory, read, stats) = match &mut backend {
            Backend::Threads => {
                let read = read_expert(
                    files,
                    request.reads,
                    request.memory.as_mut_slice(),
                    request.parallel.as_deref(),
                    request.streaming,
                );
                (request.memory, read, ReadStats::default())
            }
            #[cfg(feature = "hip")]
            Backend::Ring(reader) => match reader.read(files, request) {
                Ok((request, result, stats)) => (request.memory, result, stats),
                Err(e) => {
                    let _ = responses.send(Err(e));
                    break;
                }
            },
        };
        let response = Response {
            slot,
            memory,
            read: read.map(|()| started.map_or(0, elapsed_ns)),
            route,
            sizes,
            stats,
        };
        if responses.send(Ok(response)).is_err() {
            break;
        }
    }
}

fn read_expert(
    files: &[File],
    [gate, up, down]: [RowRead; 3],
    packed: &mut [u8],
    parallel: Option<&rayon::ThreadPool>,
    streaming: bool,
) -> io::Result<()> {
    let (gate_target, rest) = packed.split_at_mut(gate.bytes);
    let (up_target, rest) = rest.split_at_mut(up.bytes);
    let down_target = &mut rest[..down.bytes];
    let read = |part: RowRead, target: &mut [u8]| {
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
