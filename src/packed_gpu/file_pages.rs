use std::{ffi::c_void, fs::File, io, os::fd::AsRawFd, ptr::NonNull};

use crate::gguf::RowRead;

use super::check;

unsafe extern "C" {
    fn ds_gpu_host_register_file(pages: *mut c_void, bytes: usize) -> i32;
    fn ds_gpu_host_unregister_file(pages: *mut c_void);
}

pub(super) fn page_size() -> io::Result<usize> {
    usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) })
        .ok()
        .filter(|&page| page != 0)
        .ok_or_else(|| io::Error::other("invalid system page size"))
}

struct Mapping {
    address: NonNull<u8>,
    len: usize,
}

impl Mapping {
    fn open(file: &File) -> io::Result<Self> {
        let len = usize::try_from(file.metadata()?.len()).map_err(io::Error::other)?;
        let address = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ,
                libc::MAP_SHARED,
                file.as_raw_fd(),
                0,
            )
        };
        if address == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        let Some(address) = NonNull::new(address.cast()) else {
            unsafe { libc::munmap(address, len) };
            return Err(io::Error::other("GGUF mapping returned a null address"));
        };
        Ok(Self { address, len })
    }
}

impl Drop for Mapping {
    fn drop(&mut self) {
        unsafe { libc::munmap(self.address.as_ptr().cast(), self.len) };
    }
}

struct Registration(*mut c_void);

impl Drop for Registration {
    fn drop(&mut self) {
        unsafe { ds_gpu_host_unregister_file(self.0) };
    }
}

// Populate ordinary pages before HIP registration. Requesting huge pages
// here can trigger substantial memory compaction during model loading.
pub(super) struct AnonymousPages {
    // Unregister before unmapping, also on early exit.
    registrations: Vec<Registration>,
    cuts: Vec<usize>,
    mapping: Mapping,
    bytes: usize,
}

impl AnonymousPages {
    pub(super) fn new(bytes: usize) -> io::Result<Self> {
        let len = bytes
            .checked_next_multiple_of(page_size()?)
            .filter(|&n| n != 0 && n <= isize::MAX as usize)
            .ok_or_else(|| io::Error::other("invalid host cache size"))?;
        // SAFETY: private anonymous mappings are zero-initialized by Linux.
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        let Some(address) = NonNull::new(ptr.cast()) else {
            unsafe { libc::munmap(ptr, len) };
            return Err(io::Error::other("null host cache address"));
        };
        let mapping = Mapping { address, len };
        if unsafe { libc::madvise(ptr, len, libc::MADV_NOHUGEPAGE) } != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(Self {
            registrations: Vec::new(),
            cuts: Vec::new(),
            mapping,
            bytes,
        })
    }

    pub(super) fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: exclusive access to the writable portion, excluding alignment padding.
        unsafe { std::slice::from_raw_parts_mut(self.mapping.address.as_ptr(), self.bytes) }
    }

    // Keep the KFD DMA address tables small enough to avoid high-order
    // allocations during registration (#1). A single HIP copy must not
    // straddle registrations, so wait for a page-aligned expert boundary.
    pub(super) fn split_at_experts(
        &mut self,
        offsets: impl Iterator<Item = usize>,
    ) -> io::Result<()> {
        let page = page_size()?;
        self.cuts.clear();
        let mut last = 0;
        for offset in offsets {
            if offset >= last + (64 << 20) && offset < self.bytes && offset.is_multiple_of(page) {
                self.cuts.push(offset);
                last = offset;
            }
        }
        Ok(())
    }

    pub(super) fn register(&mut self) -> io::Result<()> {
        let mut offset = 0;
        for end in self.cuts.iter().copied().chain([self.mapping.len]) {
            // SAFETY: cuts are increasing and strictly inside this mapping.
            let ptr = unsafe { self.mapping.address.as_ptr().add(offset).cast() };
            let len = end - offset;
            offset = end;
            check("register copied expert pages", unsafe {
                ds_gpu_host_register_file(ptr, len)
            })?;
            self.registrations.push(Registration(ptr));
        }
        Ok(())
    }
}

pub(super) struct FilePages {
    // Drop registrations before the mappings, including on partial failure.
    registrations: Vec<Registration>,
    mappings: Vec<Mapping>,
    bytes: usize,
    pub(super) populated: usize,
}

impl FilePages {
    pub(super) fn register(
        files: &[File],
        reads: &[[RowRead; 3]],
        page: usize,
        populate: bool,
    ) -> io::Result<Self> {
        let mappings = files
            .iter()
            .map(Mapping::open)
            .collect::<io::Result<Vec<_>>>()?;
        let mut extents = Vec::with_capacity(reads.len() * 3);
        for read in reads.iter().flatten() {
            let offset = usize::try_from(read.offset).map_err(io::Error::other)?;
            let end = offset
                .checked_add(read.bytes)
                .filter(|&end| end <= mappings[read.shard].len)
                .and_then(|end| end.checked_next_multiple_of(page))
                .ok_or_else(|| io::Error::other("invalid GGUF file registration range"))?;
            extents.push((read.shard, offset / page * page, end));
        }
        extents.sort_unstable();
        let mut merged: Vec<(usize, usize, usize)> = Vec::with_capacity(extents.len());
        for (shard, start, end) in extents {
            if let Some((prior_shard, _, prior_end)) = merged.last_mut()
                && shard == *prior_shard
                && start <= *prior_end
            {
                *prior_end = (*prior_end).max(end);
            } else {
                merged.push((shard, start, end));
            }
        }
        let mut pages = Self {
            registrations: Vec::with_capacity(merged.len()),
            mappings,
            bytes: 0,
            populated: 0,
        };
        // Only hint one bounded extent ahead. The scoped worker exits
        // before the mappings can be dropped, including on registration errors.
        std::thread::scope(|scope| -> io::Result<()> {
            let (tx, rx) = std::sync::mpsc::sync_channel::<(usize, usize)>(0);
            let worker = populate
                .then(|| {
                    std::thread::Builder::new()
                        .name("hayase-populate".into())
                        .spawn_scoped(scope, move || {
                            let mut total = 0;
                            while let Ok((addr, bytes)) = rx.recv() {
                                // SAFETY: address and length were page-aligned and checked
                                // against these read-only mappings during extent collection.
                                if unsafe {
                                    libc::madvise(
                                        addr as *mut c_void,
                                        bytes,
                                        libc::MADV_POPULATE_READ,
                                    )
                                } != 0
                                {
                                    break;
                                }
                                total += bytes;
                            }
                            total
                        })
                })
                .transpose()?;
            for (index, &(shard, start, end)) in merged.iter().enumerate() {
                if worker.is_some()
                    && let Some(&(next, a, b)) = merged.get(index + 1)
                {
                    let ptr = pages.mappings[next].address.as_ptr().wrapping_add(a);
                    let _ = tx.try_send((ptr as usize, (b - a).min(16 << 20)));
                }
                let address = pages.mappings[shard]
                    .address
                    .as_ptr()
                    .wrapping_add(start)
                    .cast();
                let bytes = end - start;
                let status = unsafe { ds_gpu_host_register_file(address, bytes) };
                if status == -1 {
                    return Err(io::Error::new(
                        io::ErrorKind::OutOfMemory,
                        "not enough memory to register GGUF file pages",
                    ));
                }
                check("register GGUF file pages", status)?;
                pages.registrations.push(Registration(address));
                pages.bytes += bytes;
            }
            drop(tx);
            if let Some(worker) = worker {
                pages.populated = worker
                    .join()
                    .map_err(|_| io::Error::other("page population worker stopped"))?;
            }
            Ok(())
        })?;
        Ok(pages)
    }

    // The read was range-checked during registration. Keep this mapping alive
    // until the GPU finishes all uploads that use the address.
    pub(super) fn address(&self, read: &RowRead) -> *const c_void {
        self.mappings[read.shard]
            .address
            .as_ptr()
            .wrapping_add(read.offset as usize)
            .cast_const()
            .cast()
    }

    pub(super) fn bytes(&self) -> usize {
        self.bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registration_cuts_keep_whole_experts_and_pages() {
        let chunk = 64 << 20;
        let page = page_size().unwrap();
        let end = 4 * chunk;
        let mut pages = AnonymousPages::new(end).unwrap();
        pages
            .split_at_experts(
                [
                    0,
                    chunk - page,
                    chunk + 256,
                    chunk + page,
                    2 * chunk,
                    3 * chunk,
                    end,
                ]
                .into_iter(),
            )
            .unwrap();
        assert_eq!(pages.cuts, [chunk + page, 3 * chunk]);
    }
}
