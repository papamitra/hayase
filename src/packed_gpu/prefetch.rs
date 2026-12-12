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

const MAX_PENDING: usize = 2;
const SLOT_COUNT: usize = MAX_PENDING + 1;

struct Request {
    slot: usize,
    memory: PinnedMemory,
    reads: [RowRead; 3],
    route: (usize, usize),
    profile: bool,
    parallel: Option<Arc<rayon::ThreadPool>>,
}

struct Response {
    slot: usize,
    memory: PinnedMemory,
    read: io::Result<u64>,
    route: (usize, usize),
    sizes: [usize; 3],
}

pub(super) struct ReadyExpert {
    pub(super) slot: usize,
    pub(super) route: (usize, usize),
    pub(super) sizes: [usize; 3],
    pub(super) read_ns: u64,
}

#[derive(Clone, Copy)]
pub(super) struct PrefetchedUpload {
    pub(super) slot: usize,
    pub(super) separate: bool,
}

struct Slot {
    memory: Option<PinnedMemory>,
    done: [Event; 3],
    transferring: bool,
}

impl Slot {
    fn new(bytes: usize) -> io::Result<Self> {
        Ok(Self {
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
    responses: Receiver<Response>,
    worker: Option<JoinHandle<()>>,
    slots: [Slot; SLOT_COUNT],
    head: usize,
    pending: VecDeque<(usize, usize)>,
    slot_bytes: usize,
}

impl Prefetcher {
    pub(super) fn new(files: Vec<File>, slot_bytes: usize) -> io::Result<Self> {
        let slots = [
            Slot::new(slot_bytes)?,
            Slot::new(slot_bytes)?,
            Slot::new(slot_bytes)?,
        ];
        let (send, receive) = mpsc::sync_channel(MAX_PENDING);
        let (done, responses) = mpsc::channel();
        let worker = thread::Builder::new()
            .name("hayase-expert-read".into())
            .spawn(move || run_reader(&files, receive, done))?;
        Ok(Self {
            requests: Some(send),
            responses,
            worker: Some(worker),
            slots,
            head: 0,
            pending: VecDeque::with_capacity(MAX_PENDING),
            slot_bytes,
        })
    }

    pub(super) fn bytes(&self) -> usize {
        self.slot_bytes * SLOT_COUNT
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
    }

    // Keep two reads queued while a third slot can still be feeding GPU DMA.
    pub(super) fn start(
        &mut self,
        route: (usize, usize),
        reads: [RowRead; 3],
        profile: bool,
        parallel: Option<Arc<rayon::ThreadPool>>,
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
        self.head = (self.head + 1) % SLOT_COUNT;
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
            .map_err(|_| io::Error::other("expert read-ahead worker stopped"))?;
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

fn run_reader(files: &[File], requests: Receiver<Request>, responses: mpsc::Sender<Response>) {
    while let Ok(mut request) = requests.recv() {
        let started = request.profile.then(Instant::now);
        let sizes = request.reads.each_ref().map(|part| part.bytes);
        let read = read_expert(
            files,
            request.reads,
            request.memory.as_mut_slice(),
            request.parallel.as_deref(),
        )
        .map(|()| started.map_or(0, elapsed_ns));
        let response = Response {
            slot: request.slot,
            memory: request.memory,
            read,
            route: request.route,
            sizes,
        };
        if responses.send(response).is_err() {
            break;
        }
    }
}

fn read_expert(
    files: &[File],
    [gate, up, down]: [RowRead; 3],
    packed: &mut [u8],
    parallel: Option<&rayon::ThreadPool>,
) -> io::Result<()> {
    let (gate_target, rest) = packed.split_at_mut(gate.bytes);
    let (up_target, rest) = rest.split_at_mut(up.bytes);
    let down_target = &mut rest[..down.bytes];
    let read =
        |part: RowRead, target: &mut [u8]| files[part.shard].read_exact_at(target, part.offset);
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
