use std::{ffi::c_void, io};

use super::{
    Event, check, ds_gpu_copy_to_cache, ds_gpu_default_stream_wait, ds_gpu_event_wait,
    ds_gpu_host_alloc, ds_gpu_host_free, ds_gpu_stream_create, ds_gpu_stream_destroy,
    ds_gpu_stream_sync, ds_gpu_upload_async, resident::host_available,
};

pub(super) struct CopyStream(pub(super) *mut c_void);

impl CopyStream {
    pub(super) fn new() -> io::Result<Self> {
        let mut stream = std::ptr::null_mut();
        check("create weight copy stream", unsafe {
            ds_gpu_stream_create(&mut stream)
        })?;
        Ok(Self(stream))
    }
}

impl Drop for CopyStream {
    fn drop(&mut self) {
        unsafe {
            let _ = ds_gpu_stream_sync(self.0);
            ds_gpu_stream_destroy(self.0);
        }
    }
}

pub(super) struct PinnedMemory {
    #[cfg(feature = "hip")]
    pages: Option<super::file_pages::AnonymousPages>,
    pub(super) address: *mut c_void,
    bytes: usize,
}

// Ownership moves between the reader and the submitting thread. The submitting
// thread waits for all DMA reads before giving the allocation back to the reader.
unsafe impl Send for PinnedMemory {}

impl PinnedMemory {
    #[cfg(feature = "hip")]
    pub(super) fn register(mut pages: super::file_pages::AnonymousPages) -> io::Result<Self> {
        pages.register()?;
        let slice = pages.as_mut_slice();
        Ok(Self {
            address: slice.as_mut_ptr().cast(),
            bytes: slice.len(),
            pages: Some(pages),
        })
    }

    pub(super) fn new(bytes: usize) -> io::Result<Self> {
        let mut address = std::ptr::null_mut();
        let status = unsafe { ds_gpu_host_alloc(&mut address, bytes) };
        if status == -1 {
            return Err(io::Error::new(
                io::ErrorKind::OutOfMemory,
                format!("could not allocate {bytes} pinned host bytes"),
            ));
        }
        check("allocate pinned weight buffer", status)?;
        unsafe { address.cast::<u8>().write_bytes(0, bytes) };
        Ok(Self {
            address,
            bytes,
            #[cfg(feature = "hip")]
            pages: None,
        })
    }

    pub(super) fn as_mut_slice(&mut self) -> &mut [u8] {
        // The allocation is uniquely owned and was initialized by new().
        unsafe { std::slice::from_raw_parts_mut(self.address.cast(), self.bytes) }
    }

    pub(super) fn bytes(&self) -> usize {
        self.bytes
    }
}

impl Drop for PinnedMemory {
    fn drop(&mut self) {
        #[cfg(feature = "hip")]
        if self.pages.is_some() {
            return; // The registration and its mapping own this address.
        }
        unsafe { ds_gpu_host_free(self.address) };
    }
}

pub(super) struct PinnedBuffer {
    memory: Option<PinnedMemory>,
    done: Event,
    state: Transfer,
}

#[derive(Clone, Copy)]
enum Transfer {
    Idle,
    Recorded,
    Unfenced,
}

// A reader can borrow the bytes, but only the submitting thread can
// consume the token and start DMA. The event stays on that thread.
#[cfg(feature = "cuda")]
pub(super) struct DirectTarget<'a>(&'a mut PinnedMemory);

#[cfg(feature = "cuda")]
impl DirectTarget<'_> {
    pub(super) fn buffer(&mut self) -> &mut [u8] {
        self.0.as_mut_slice()
    }
}

impl PinnedBuffer {
    pub(super) fn new(bytes: usize) -> io::Result<Self> {
        Ok(Self {
            memory: Some(PinnedMemory::new(bytes)?),
            done: Event::new()?,
            state: Transfer::Idle,
        })
    }

    pub(super) fn prepare(&mut self, bytes: usize) -> io::Result<&mut [u8]> {
        self.wait()?;
        // The allocation is owned by this slot and no upload still reads it.
        Ok(&mut self.memory_mut()?.as_mut_slice()[..bytes])
    }

    fn memory_mut(&mut self) -> io::Result<&mut PinnedMemory> {
        self.memory
            .as_mut()
            .ok_or_else(|| io::Error::other("weight read still pending"))
    }

    #[cfg(feature = "cuda")]
    pub(super) fn take_for_read(&mut self) -> io::Result<PinnedMemory> {
        self.wait()?;
        self.memory
            .take()
            .ok_or_else(|| io::Error::other("weight read still pending"))
    }

    #[cfg(feature = "cuda")]
    pub(super) fn return_from_read(&mut self, memory: PinnedMemory) {
        debug_assert!(self.memory.is_none());
        self.memory = Some(memory);
    }

    #[cfg(feature = "cuda")]
    pub(super) fn direct_read(
        &mut self,
        dst: *mut c_void,
        bytes: usize,
        stream: Option<*mut c_void>,
    ) -> io::Result<(
        DirectTarget<'_>,
        impl FnOnce(DirectTarget<'_>, usize) -> io::Result<()> + '_,
    )> {
        self.wait()?;
        let memory = self
            .memory
            .as_mut()
            .ok_or_else(|| io::Error::other("weight read still pending"))?;
        let source = memory.address;
        let state = &mut self.state;
        let event = self.done.0;
        Ok((
            DirectTarget(memory),
            move |target: DirectTarget<'_>, offset| {
                let capacity = target.0.bytes;
                if source != target.0.address || offset > capacity || bytes > capacity - offset {
                    return Err(io::Error::other("invalid direct read range"));
                }
                // On failure the backend drains the stream before returning.
                check("enqueue direct expert matrix", unsafe {
                    ds_gpu_copy_to_cache(
                        dst,
                        source.wrapping_add(offset),
                        bytes,
                        stream.unwrap_or(std::ptr::null_mut()),
                        event,
                    )
                })?;
                *state = Transfer::Recorded;
                Ok(())
            },
        ))
    }

    pub(super) fn upload(
        &mut self,
        dst: *mut c_void,
        bytes: usize,
        copy_stream: Option<*mut c_void>,
    ) -> io::Result<()> {
        self.upload_range(dst, 0, bytes, copy_stream)
    }

    pub(super) fn upload_range(
        &mut self,
        dst: *mut c_void,
        offset: usize,
        bytes: usize,
        copy_stream: Option<*mut c_void>,
    ) -> io::Result<()> {
        let memory = self.memory_mut()?;
        if offset > memory.bytes || bytes > memory.bytes - offset {
            return Err(io::Error::other("invalid pinned weight range"));
        }
        let source = memory.address.wrapping_add(offset);
        if let Some(stream) = copy_stream {
            check("enqueue cache upload and compute dependency", unsafe {
                ds_gpu_copy_to_cache(dst, source, bytes, stream, self.done.0)
            })?;
            self.state = Transfer::Recorded;
            return Ok(());
        }
        check("enqueue packed GPU upload", unsafe {
            ds_gpu_upload_async(dst, source, bytes)
        })?;
        self.state = Transfer::Unfenced;
        self.done.record()?;
        self.state = Transfer::Recorded;
        Ok(())
    }

    fn wait(&mut self) -> io::Result<()> {
        let status = match self.state {
            Transfer::Idle => return Ok(()),
            Transfer::Recorded => unsafe { ds_gpu_event_wait(self.done.0) },
            Transfer::Unfenced => unsafe { ds_gpu_default_stream_wait() },
        };
        check("wait for pinned weight buffer", status)?;
        self.state = Transfer::Idle;
        Ok(())
    }
}

impl Drop for PinnedBuffer {
    fn drop(&mut self) {
        if self.wait().is_err() {
            let _ = unsafe { ds_gpu_default_stream_wait() };
        }
    }
}

pub(super) struct Pipeline {
    copy_stream: Option<CopyStream>,
    slots: Vec<PinnedBuffer>,
    slot_bytes: usize,
    head: usize,
}

impl Pipeline {
    pub(super) fn reserve(slot_bytes: usize) -> Option<Self> {
        if slot_bytes == 0 || slot_bytes.checked_mul(2)? > host_available() / 16 {
            return None;
        }
        Some(Self {
            slots: vec![
                PinnedBuffer::new(slot_bytes).ok()?,
                PinnedBuffer::new(slot_bytes).ok()?,
            ],
            slot_bytes,
            head: 0,
            copy_stream: None,
        })
    }

    pub(super) fn bytes(&self) -> usize {
        self.slot_bytes * self.slots.len()
    }

    #[cfg(feature = "hip")]
    pub(super) fn extend_for_file_misses(&mut self, budget: usize) {
        // Keep up to three experts' gate, up and down matrices in flight.
        // Each slot has its own DMA fence, so a partial ring is usable too.
        let extra = (budget / self.slot_bytes).min(9 - self.slots.len());
        for _ in 0..extra {
            let Ok(slot) = PinnedBuffer::new(self.slot_bytes) else {
                break;
            };
            self.slots.push(slot);
        }
    }

    pub(super) fn enable_copy_stream(&mut self) -> io::Result<()> {
        if self.copy_stream.is_none() {
            self.copy_stream = Some(CopyStream::new()?);
        }
        Ok(())
    }

    pub(super) fn has_copy_stream(&self) -> bool {
        self.copy_stream.is_some()
    }

    pub(super) fn copy_stream(&self) -> Option<*mut c_void> {
        self.copy_stream.as_ref().map(|stream| stream.0)
    }

    pub(super) fn next(
        &mut self,
        bytes: usize,
        copy_safe: bool,
    ) -> Option<(&mut PinnedBuffer, Option<*mut c_void>)> {
        if bytes > self.slot_bytes {
            return None;
        }
        let head = self.head;
        self.head = (head + 1) % self.slots.len();
        let stream = self
            .copy_stream
            .as_ref()
            .filter(|_| copy_safe)
            .map(|stream| stream.0);
        Some((&mut self.slots[head], stream))
    }
}

#[cfg(all(test, feature = "hip"))]
mod tests {
    use super::*;
    use crate::packed_gpu::{Buffer, ds_gpu_download};

    #[test]
    #[ignore = "requires the configured GPU"]
    fn file_miss_ring_respects_budget_and_fences_on_wrap() -> io::Result<()> {
        const BYTES: usize = 4096;
        let mut pipeline = Pipeline::reserve(BYTES).expect("two staging slots");
        pipeline.enable_copy_stream()?;
        let mut expected = vec![0u8; 25 * BYTES];
        let device = Buffer::new(expected.len())?;
        for (budget, slots) in [(BYTES - 1, 2), (3 * BYTES, 5), (20 * BYTES, 9)] {
            pipeline.extend_for_file_misses(budget);
            assert_eq!(pipeline.bytes(), slots * BYTES);
            assert!(pipeline.next(BYTES + 1, true).is_none());
            for (i, part) in expected.chunks_mut(BYTES).enumerate() {
                part.fill((slots + i) as u8);
                let (slot, stream) = pipeline.next(BYTES, i % 2 == 0).unwrap();
                slot.prepare(BYTES)?.copy_from_slice(part);
                slot.upload(device.at(i * BYTES), BYTES, stream)?;
            }
            let mut actual = vec![0u8; expected.len()];
            check("download staged weights", unsafe {
                ds_gpu_download(actual.as_mut_ptr().cast(), device.address, actual.len())
            })?;
            assert_eq!(actual, expected);
        }
        Ok(())
    }
}
