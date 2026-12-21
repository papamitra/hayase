use std::{ffi::c_void, io};

use rayon::prelude::*;

use crate::gguf::Gguf;

#[cfg(feature = "hip")]
use super::file_pages::{FilePages, page_size};
use super::{
    Event, check, ds_gpu_copy_to_cache, ds_gpu_default_stream_wait, ds_gpu_upload_expert,
    ds_gpu_wait_for_weight_copy,
    pipeline::PinnedMemory,
    resident::{ALIGNMENT, host_available},
    routed::{RoutedWeights, ranked_experts},
};

pub(super) fn host_cache_budget(limit: usize, headroom: Option<usize>) -> usize {
    let headroom = if cfg!(feature = "hip") {
        headroom.unwrap_or(14 << 30)
    } else {
        32 << 30
    };
    let available = host_available().saturating_sub(headroom);
    let limit = if cfg!(feature = "hip") {
        limit.min(108 << 30)
    } else {
        limit
    };
    limit.min(available)
}

// Long-term DMA pins cannot stay on CMA pages. On the 128 GiB R9700
// host, about 13 GiB can return to CMA when Linux reclaims file pages,
// even if CmaFree is small when we sample MemAvailable. Keep another
// 3 GiB for the driver, page tables and the rest of the system.
#[cfg(feature = "hip")]
fn pin_budget(budget: usize, available: usize) -> usize {
    budget.min(available.saturating_sub(16 << 30))
}

#[cfg(feature = "hip")]
#[repr(C)]
#[derive(Clone, Copy)]
struct FileExpertTransfer {
    sources: [*const c_void; 3],
    destinations: [*mut c_void; 3],
    sizes: [usize; 3],
    copy_safe: u8,
}

#[cfg(feature = "hip")]
const _: () = assert!(size_of::<FileExpertTransfer>() == 80);

#[cfg(feature = "hip")]
unsafe extern "C" {
    fn ds_gpu_upload_file_experts(
        transfers: *const FileExpertTransfer,
        count: u32,
        copy_stream: *mut c_void,
        ready: *mut c_void,
        gate_ready: *mut c_void,
    ) -> i32;
    pub(super) fn ds_gpu_upload_file_expert(
        sources: *const *const c_void,
        destinations: *const *mut c_void,
        sizes: *const usize,
        stream: *mut c_void,
        events: *const *mut c_void,
    ) -> i32;
}

enum Backing {
    Copy(PinnedMemory),
    #[cfg(feature = "hip")]
    File(FilePages),
}

#[derive(Clone, Copy)]
enum Source {
    Copy(usize),
    #[cfg(feature = "hip")]
    File([*const c_void; 3]),
}

#[derive(Clone, Copy)]
struct Slot {
    source: Source,
    sizes: [usize; 3],
}

#[cfg(feature = "hip")]
fn batch_sizes(
    source: Source,
    dst: [*mut c_void; 3],
    sizes: [usize; 3],
    split: bool,
) -> [usize; 3] {
    // Copy slots pack three matrices in a single pinned allocation. File
    // registrations can be separate even when their addresses are adjacent.
    // Never merge across the event between gate/up and down.
    if !split
        && matches!(source, Source::Copy(_))
        && dst[1] == dst[0].wrapping_byte_add(sizes[0])
        && dst[2] == dst[1].wrapping_byte_add(sizes[1])
    {
        [sizes.iter().sum(), 0, 0]
    } else {
        sizes
    }
}

struct Placement {
    layer: usize,
    expert: usize,
    offset: usize,
    sizes: [usize; 3],
    stride: usize,
}

fn place(
    vram: &RoutedWeights,
    counts: &[Vec<u32>],
    budget: usize,
    reserved_bytes: impl Fn([usize; 3]) -> usize,
) -> (Vec<Placement>, usize) {
    if let Some(order) = &vram.global_order {
        let mut placements = Vec::new();
        let mut used = 0;
        for &(layer, expert) in order {
            if let Some(sizes) = vram.missing_sizes(layer, expert) {
                let stride = reserved_bytes(sizes);
                if stride <= budget - used {
                    placements.push(Placement {
                        layer,
                        expert,
                        offset: used,
                        sizes,
                        stride,
                    });
                    used += stride;
                }
            }
        }
        return (placements, used);
    }
    let mut ranks = counts
        .iter()
        .enumerate()
        .map(|(layer, counts)| {
            ranked_experts(counts)
                .into_iter()
                .filter_map(move |expert| {
                    vram.missing_sizes(layer, expert)
                        .map(|sizes| (expert, sizes))
                })
        })
        .collect::<Vec<_>>();
    let mut placements = Vec::new();
    let mut used = 0;
    // Give each layer space for its most-used candidates before adding lower ranks.
    loop {
        let start = used;
        for (layer, rank) in ranks.iter_mut().enumerate() {
            if let Some((expert, sizes)) = rank.next() {
                let stride = reserved_bytes(sizes);
                if stride <= budget - used {
                    placements.push(Placement {
                        layer,
                        expert,
                        offset: used,
                        sizes,
                        stride,
                    });
                    used += stride;
                }
            }
        }
        if used == start {
            return (placements, used);
        }
    }
}

fn populate_cache(
    model: &Gguf,
    names: &[[&str; 3]],
    counts: &[Vec<u32>],
    placements: &[Placement],
    mut remaining: &mut [u8],
    pool: Option<&rayon::ThreadPool>,
    #[cfg(feature = "hip")] direct: Option<(&super::aligned::Shards, &[Option<std::fs::File>])>,
) -> io::Result<Vec<Vec<Option<Slot>>>> {
    let count = placements.len();
    let mut slots = counts
        .iter()
        .map(|layer| vec![None; layer.len()])
        .collect::<Vec<_>>();

    let mut jobs = Vec::with_capacity(count * 3);
    // Split the arena before launching workers so every write has a disjoint range.
    for &Placement {
        layer,
        expert,
        offset,
        sizes,
        stride,
    } in placements
    {
        let (buffer, tail) = remaining.split_at_mut(stride);
        remaining = tail;
        slots[layer][expert] = Some(Slot {
            source: Source::Copy(offset),
            sizes,
        });
        let mut buffer = buffer;
        for (name, size) in names[layer].into_iter().zip(sizes) {
            let rows = model.tensor(name)?.dimensions[1];
            let (part, rest) = buffer.split_at_mut(size);
            #[cfg(feature = "hip")]
            jobs.push((model.row_read(name, expert as u64 * rows, size)?, part));
            #[cfg(feature = "cuda")]
            jobs.push((name, expert as u64 * rows, part));
            buffer = rest;
        }
    }
    #[cfg(feature = "hip")]
    let load = {
        // The destination slots stay in profile order. Walk each shard in
        // offset order so loading the arena does not bounce between layers.
        jobs.sort_unstable_by_key(|(read, _)| (read.shard, read.offset));
        let files = model.clone_shards()?;
        move |scratch: &mut Vec<u8>, (read, part): (crate::gguf::RowRead, &mut [u8])| {
            if let Some((d, mirrors)) = direct {
                scratch.resize(
                    read.bytes
                        .checked_add(d.extra)
                        .ok_or_else(|| io::Error::other("direct preload overflow"))?,
                    0,
                );
                // Workers pull new jobs as soon as their own SSD finishes.
                // Keep the single-threaded and unmirrored paths unchanged.
                let replica = pool
                    .and_then(|p| p.current_thread_index())
                    .filter(|thread| thread % 2 == 1)
                    .and_then(|_| mirrors.get(read.shard))
                    .and_then(Option::as_ref);
                let start = d.preload(&read, scratch, replica)?;
                part.copy_from_slice(&scratch[start..start + read.bytes]);
                return Ok(());
            }
            super::prefetch::read_streaming(&files[read.shard], part, read.offset)
        }
    };
    #[cfg(feature = "cuda")]
    let load = |_: &mut Vec<u8>, (name, row, part): (&str, u64, &mut [u8])| {
        model.read_rows(name, row, part)
    };
    if let Some(pool) = pool {
        pool.install(|| jobs.into_par_iter().try_for_each_init(Vec::new, load))?;
    } else {
        let mut scratch = Vec::new();
        jobs.into_iter()
            .try_for_each(|job| load(&mut scratch, job))?;
    }
    Ok(slots)
}

/// Read-only packed expert weights in RAM, keyed by the model's layer and expert ID.
pub(super) struct HostExperts {
    backing: Backing,
    slots: Vec<Vec<Option<Slot>>>,
    count: usize,
    upload_done: Event,
    #[cfg(feature = "hip")]
    split: [Event; 2],
}

impl HostExperts {
    pub(super) fn load(
        model: &Gguf,
        names: &[[&str; 3]],
        counts: &[Vec<u32>],
        vram: &RoutedWeights,
        mut budget: usize,
        pool: Option<&rayon::ThreadPool>,
        #[cfg(feature = "hip")] direct: Option<(&super::aligned::Shards, &[Option<std::fs::File>])>,
    ) -> io::Result<Option<Self>> {
        #[cfg(feature = "hip")]
        let pin = std::env::var("HAYASE_PIN_HOST_EXPERTS").as_deref() == Ok("1");
        #[cfg(feature = "hip")]
        if pin && budget >= 1 << 30 {
            let safe = pin_budget(budget, host_available());
            if safe < budget {
                eprintln!(
                    "HAYASE_PIN_HOST_EXPERTS: reducing host expert cache budget from {budget} to {safe} bytes to reserve 16 GiB for the system."
                );
                budget = safe;
            }
        }
        let populate = |placements: &[Placement], memory: &mut [u8]| {
            populate_cache(
                model,
                names,
                counts,
                placements,
                memory,
                pool,
                #[cfg(feature = "hip")]
                direct,
            )
        };
        let (slots, memory, count) = loop {
            let (placements, used) = place(vram, counts, budget, |sizes| {
                sizes.iter().sum::<usize>().next_multiple_of(ALIGNMENT)
            });
            if used == 0 {
                return Ok(None);
            }
            #[cfg(feature = "hip")]
            if used >= 1 << 30
                && let Ok(mut pages) = super::file_pages::AnonymousPages::new(used)
            {
                pages.split_at_experts(placements.iter().map(|p| p.offset))?;
                // Pin before preload so Linux need not fault swapped pages
                // back in under memory pressure after filling the arena.
                if pin && let Err(error) = pages.pin() {
                    eprintln!(
                        "HAYASE_PIN_HOST_EXPERTS: cannot pin {used} bytes via io_uring ({error}). Check RLIMIT_MEMLOCK. Continuing with HIP registration only."
                    );
                }
                let slots = populate(&placements, pages.as_mut_slice())?;
                // A failed registration drops the mapping before retrying
                // with the original HIP allocator and the same placement.
                if let Ok(memory) = PinnedMemory::register(pages) {
                    break (slots, memory, placements.len());
                }
                if pin {
                    eprintln!(
                        "HAYASE_PIN_HOST_EXPERTS: HIP registration failed. Using the HIP allocator without Linux pins."
                    );
                }
            }
            match PinnedMemory::new(used) {
                Ok(mut memory) => {
                    break (
                        populate(&placements, memory.as_mut_slice())?,
                        memory,
                        placements.len(),
                    );
                }
                Err(error) if error.kind() == io::ErrorKind::OutOfMemory => budget = used / 2,
                Err(error) => return Err(error),
            }
        };
        let upload_done = Event::new()?;
        #[cfg(feature = "hip")]
        {
            // Reclaim during preload can leave the compute queue evicted.
            // Confirm it can execute before advertising readiness.
            upload_done.record()?;
            check("wait for GPU after host preload", unsafe {
                super::ds_gpu_event_wait(upload_done.0)
            })?;
        }
        Ok(Some(Self {
            backing: Backing::Copy(memory),
            slots,
            count,
            upload_done,
            #[cfg(feature = "hip")]
            split: [Event::new()?, Event::new()?],
        }))
    }

    #[cfg(feature = "hip")]
    pub(super) fn load_file(
        model: &Gguf,
        names: &[[&str; 3]],
        counts: &[Vec<u32>],
        vram: &RoutedWeights,
        mut budget: usize,
        populate: bool,
    ) -> io::Result<Option<Self>> {
        let page = page_size()?;
        let files = model.clone_shards()?;
        loop {
            // Charge each tensor for the worst possible page alignment. Adjacent
            // experts can share those pages when the ranges are registered.
            let (placements, used) = place(vram, counts, budget, |sizes| {
                sizes
                    .into_iter()
                    .map(|size| (size + page - 1).next_multiple_of(page))
                    .sum()
            });
            if placements.is_empty() {
                return Ok(None);
            }
            let reads = placements
                .iter()
                .map(|entry| {
                    let [gate, up, down] = names[entry.layer];
                    let [gate_size, up_size, down_size] = entry.sizes;
                    let id = entry.expert as u64;
                    Ok([
                        model.row_read(gate, id * model.tensor(gate)?.dimensions[1], gate_size)?,
                        model.row_read(up, id * model.tensor(up)?.dimensions[1], up_size)?,
                        model.row_read(down, id * model.tensor(down)?.dimensions[1], down_size)?,
                    ])
                })
                .collect::<io::Result<Vec<_>>>()?;
            let pages = match FilePages::register(&files, &reads, page, populate) {
                Ok(pages) => pages,
                Err(error) if error.kind() == io::ErrorKind::OutOfMemory => {
                    budget = used / 2;
                    continue;
                }
                Err(error) => return Err(error),
            };
            let count = placements.len();
            let mut slots = counts
                .iter()
                .map(|layer| vec![None; layer.len()])
                .collect::<Vec<_>>();
            for (entry, reads) in placements.into_iter().zip(&reads) {
                slots[entry.layer][entry.expert] = Some(Slot {
                    source: Source::File(std::array::from_fn(|part| pages.address(&reads[part]))),
                    sizes: entry.sizes,
                });
            }
            return Ok(Some(Self {
                backing: Backing::File(pages),
                slots,
                count,
                upload_done: Event::new()?,
                split: [Event::new()?, Event::new()?],
            }));
        }
    }

    pub(super) fn backing(&self) -> &'static str {
        match self.backing {
            Backing::Copy(_) => "copy",
            #[cfg(feature = "hip")]
            Backing::File(_) => "file",
        }
    }

    pub(super) fn populated_bytes(&self) -> usize {
        match &self.backing {
            Backing::Copy(_) => 0,
            #[cfg(feature = "hip")]
            Backing::File(pages) => pages.populated,
        }
    }

    pub(super) fn count(&self) -> usize {
        self.count
    }

    pub(super) fn bytes(&self) -> usize {
        match &self.backing {
            Backing::Copy(memory) => memory.bytes(),
            #[cfg(feature = "hip")]
            Backing::File(pages) => pages.bytes(),
        }
    }

    #[cfg(feature = "hip")]
    pub(super) fn upload_host_batch(
        &self,
        claims: &[Option<super::Claim>],
        stream: Option<*mut c_void>,
        defer_wait: bool,
    ) -> io::Result<()> {
        let mut transfers = [FileExpertTransfer {
            sources: [std::ptr::null(); 3],
            destinations: [std::ptr::null_mut(); 3],
            sizes: [0; 3],
            copy_safe: 0,
        }; super::MAX_EXPERT_BATCH];
        for (entry, claim) in transfers.iter_mut().zip(claims) {
            let claim = claim.expect("checked host expert batch");
            let (layer, expert) = claim.route();
            let Some(Slot { source, sizes }) = self.slots[layer][expert] else {
                return Err(io::Error::other("missing host weights for batched expert"));
            };
            let sources = match (&self.backing, source) {
                (Backing::File(_), Source::File(addresses)) => addresses,
                (Backing::Copy(memory), Source::Copy(offset)) => {
                    // The copy arena packs gate, up and down without device padding.
                    let start = memory.address.wrapping_byte_add(offset).cast_const();
                    [
                        start,
                        start.wrapping_byte_add(sizes[0]),
                        start.wrapping_byte_add(sizes[0] + sizes[1]),
                    ]
                }
                _ => unreachable!("expert slot and backing must match"),
            };
            if sizes != claim.sizes {
                return Err(io::Error::other("host and device expert sizes disagree"));
            }
            *entry = FileExpertTransfer {
                sources,
                destinations: claim.addresses,
                sizes: batch_sizes(source, claim.addresses, sizes, defer_wait),
                copy_safe: u8::from(claim.copy_safe),
            };
        }
        let (gate, done) = if defer_wait {
            let [gate, down] = &self.split;
            (gate.0, down.0)
        } else {
            (std::ptr::null_mut(), self.upload_done.0)
        };
        check("upload host experts", unsafe {
            ds_gpu_upload_file_experts(
                transfers.as_ptr(),
                claims.len() as u32,
                stream.unwrap_or(std::ptr::null_mut()),
                done,
                gate,
            )
        })
    }

    #[cfg(feature = "hip")]
    pub(super) fn batch_events(&self) -> &[Event; 2] {
        &self.split
    }

    #[cfg(feature = "hip")]
    pub(super) fn wait_host_batch(&self, index: usize) -> io::Result<()> {
        check("wait for decode expert transfers", unsafe {
            ds_gpu_wait_for_weight_copy(self.batch_events()[index].0)
        })
    }

    pub(super) fn copy_matrices(
        &self,
        (layer, id): (usize, usize),
        sizes: [usize; 3],
    ) -> Option<[Vec<u8>; 3]> {
        let slot = self.slots.get(layer)?.get(id)?.as_ref()?;
        if slot.sizes != sizes {
            return None;
        }
        let sources = match (&self.backing, slot.source) {
            (Backing::Copy(mem), Source::Copy(offset)) => {
                let p = mem.address.wrapping_byte_add(offset).cast_const();
                [
                    p,
                    p.wrapping_byte_add(sizes[0]),
                    p.wrapping_byte_add(sizes[0] + sizes[1]),
                ]
            }
            #[cfg(feature = "hip")]
            (Backing::File(_), Source::File(p)) => p,
            #[cfg(feature = "hip")]
            _ => return None,
        };
        // Slots point to immutable, initialized matrix spans owned by self.
        // Give the worker its own copy in case GPU submission fails early.
        Some(std::array::from_fn(|i| {
            unsafe { std::slice::from_raw_parts(sources[i].cast::<u8>(), sizes[i]) }.to_vec()
        }))
    }
    pub(super) fn contains(&self, (layer, expert): (usize, usize)) -> bool {
        self.slots
            .get(layer)
            .and_then(|slots| slots.get(expert))
            .is_some_and(Option::is_some)
    }

    pub(super) fn upload(
        &self,
        (layer, expert): (usize, usize),
        destinations: [*mut c_void; 3],
        sizes: [usize; 3],
        stream: Option<*mut c_void>,
    ) -> io::Result<bool> {
        let Some(slot) = self
            .slots
            .get(layer)
            .and_then(|layer| layer.get(expert))
            .copied()
            .flatten()
        else {
            return Ok(false);
        };
        if sizes != slot.sizes {
            return Err(io::Error::other("host and device expert sizes disagree"));
        }
        let stream_address = stream.unwrap_or(std::ptr::null_mut());
        if let (Backing::Copy(memory), Source::Copy(offset)) = (&self.backing, slot.source)
            && destinations[1] == destinations[0].wrapping_byte_add(sizes[0])
            && destinations[2] == destinations[1].wrapping_byte_add(sizes[1])
        {
            // The host cache packs the matrices without padding. When the device
            // slot has the same layout, all three matrices share one DMA copy.
            check("upload contiguous host-cached expert", unsafe {
                ds_gpu_copy_to_cache(
                    destinations[0],
                    memory.address.wrapping_byte_add(offset),
                    sizes.iter().sum(),
                    stream_address,
                    self.upload_done.0,
                )
            })?;
            return Ok(true);
        }
        // Only the final recording is needed. Unlike read-ahead, this consumer
        // waits for the whole expert before using any matrix.
        let events = [self.upload_done.0; 3];
        let status = match (&self.backing, slot.source) {
            (Backing::Copy(memory), Source::Copy(offset)) => unsafe {
                ds_gpu_upload_expert(
                    memory.address.cast::<u8>().wrapping_add(offset).cast(),
                    destinations.as_ptr(),
                    sizes.as_ptr(),
                    stream_address,
                    events.as_ptr(),
                )
            },
            #[cfg(feature = "hip")]
            (Backing::File(_), Source::File(sources)) => unsafe {
                ds_gpu_upload_file_expert(
                    sources.as_ptr(),
                    destinations.as_ptr(),
                    sizes.as_ptr(),
                    stream_address,
                    events.as_ptr(),
                )
            },
            #[cfg(feature = "hip")]
            _ => unreachable!("expert slot and backing must match"),
        };
        check("upload host-cached expert", status)?;
        if stream.is_some() {
            check(
                "wait for host-cached expert on the compute stream",
                unsafe { ds_gpu_wait_for_weight_copy(self.upload_done.0) },
            )?;
        }
        Ok(true)
    }
}

impl Drop for HostExperts {
    fn drop(&mut self) {
        // The owned copy stream is drained by Pipeline. Transfers can also use
        // the default stream when a device slot was recently used by a kernel.
        let _ = unsafe { ds_gpu_default_stream_wait() };
    }
}

#[cfg(test)]
mod tests {
    use super::{
        super::{Buffer, ds_gpu_download, ds_gpu_upload, pipeline::Pipeline},
        *,
    };

    #[cfg(feature = "hip")]
    #[test]
    fn pin_budget_keeps_headroom_without_raising_existing_limits() {
        assert_eq!(pin_budget(105 << 30, 115 << 30), 99 << 30);
        assert_eq!(pin_budget(98 << 30, 115 << 30), 98 << 30);
        assert_eq!(pin_budget(105 << 30, 150 << 30), 105 << 30);
        assert_eq!(pin_budget(1 << 30, 15 << 30), 0);
    }

    #[test]
    #[ignore = "requires the configured GPU"]
    fn copied_expert_upload_preserves_packed_and_padded_slots() -> io::Result<()> {
        let mut host = PinnedMemory::new(48)?;
        host.as_mut_slice().copy_from_slice(&test_bytes());
        check_upload(host)
    }

    #[cfg(feature = "hip")]
    #[test]
    #[ignore = "requires R9700"]
    fn registered_expert_upload_preserves_packed_and_padded_slots() -> io::Result<()> {
        let mut pages = super::super::file_pages::AnonymousPages::new(48)?;
        pages.as_mut_slice().copy_from_slice(&test_bytes());
        let host = PinnedMemory::register(pages)?;
        assert_eq!(host.bytes(), 48);
        check_upload(host)
    }

    #[cfg(feature = "hip")]
    #[test]
    #[ignore = "requires R9700 and io_uring fixed buffers"]
    fn pinned_expert_upload_survives_pageout_request() -> io::Result<()> {
        let mut pages = super::super::file_pages::AnonymousPages::new(48)?;
        pages.pin()?;
        pages.as_mut_slice().copy_from_slice(&test_bytes());
        let host = PinnedMemory::register(pages)?;
        // SAFETY: this test owns the entire anonymous page. PAGEOUT asks
        // Linux to reclaim it without discarding its contents.
        if unsafe { libc::madvise(host.address, host.bytes(), libc::MADV_PAGEOUT) } != 0 {
            return Err(io::Error::last_os_error());
        }
        check_upload(host)
    }

    #[cfg(feature = "hip")]
    #[test]
    fn batch_merge_respects_slot_layout_and_fences() {
        let mut out = [0u8; 64];
        let base = out.as_mut_ptr().cast::<c_void>();
        let sizes = [8, 24, 16];
        let packed = [base, base.wrapping_byte_add(8), base.wrapping_byte_add(32)];
        let src = Source::Copy(0);
        assert_eq!(batch_sizes(src, packed, sizes, false), [48, 0, 0]);
        assert_eq!(batch_sizes(src, packed, sizes, true), sizes);
        let file = Source::File(packed.map(|p| p.cast_const()));
        assert_eq!(batch_sizes(file, packed, sizes, false), sizes);
        for index in [1, 2] {
            let mut padded = packed;
            padded[index] = padded[index].wrapping_byte_add(8);
            assert_eq!(batch_sizes(src, padded, sizes, false), sizes);
        }
    }

    fn test_bytes() -> [u8; 48] {
        std::array::from_fn(|i| (i * 37) as u8)
    }

    fn check_upload(host: PinnedMemory) -> io::Result<()> {
        let sizes = [8, 24, 16];
        let packed = test_bytes();
        let cache = HostExperts {
            backing: Backing::Copy(host),
            slots: vec![vec![Some(Slot {
                source: Source::Copy(0),
                sizes,
            })]],
            count: 1,
            upload_done: Event::new()?,
            #[cfg(feature = "hip")]
            split: [Event::new()?, Event::new()?],
        };
        let gpu = Buffer::new(768)?;
        let mut pipeline = Pipeline::reserve(1024).expect("small pinned staging buffer");
        pipeline.enable_copy_stream()?;
        for stream in [None, pipeline.copy_stream()] {
            for offsets in [[0, 8, 32], [0, 256, 512]] {
                let mut expected = [0xFFu8; 768];
                check("reset expert test buffer", unsafe {
                    ds_gpu_upload(gpu.address, expected.as_ptr().cast(), expected.len())
                })?;
                // The nonblocking copy stream must not race the test's pageable
                // reset upload on the default stream.
                check("complete expert test reset", unsafe {
                    ds_gpu_default_stream_wait()
                })?;
                let destinations = offsets.map(|offset| gpu.at(offset));
                assert!(cache.upload((0, 0), destinations, sizes, stream)?);
                let mut received = [0u8; 768];
                check("download expert slot", unsafe {
                    ds_gpu_download(received.as_mut_ptr().cast(), gpu.address, received.len())
                })?;
                let mut start = 0;
                for (offset, bytes) in offsets.into_iter().zip(sizes) {
                    expected[offset..offset + bytes].copy_from_slice(&packed[start..start + bytes]);
                    start += bytes;
                }
                assert_eq!(received, expected);
            }
        }
        Ok(())
    }
}
