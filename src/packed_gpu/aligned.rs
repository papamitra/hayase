//! Direct I/O on separate file descriptions, including unaligned GGUF rows.
use crate::gguf::{Gguf, RowRead};
use std::{
    fs::File,
    io,
    os::{
        fd::AsRawFd,
        unix::fs::{FileExt, OpenOptionsExt},
    },
};
pub(super) const ALIGN: usize = 4096;

pub(super) struct Shards {
    pub(super) files: Vec<File>,
    pub(super) alignment: Vec<Alignment>,
    pub(super) extra: usize,
}
impl Shards {
    pub(super) fn open(model: &Gguf) -> io::Result<Self> {
        // Reopen the same inodes. Changing the original open file description
        // would also force alignment on small, unrelated GGUF reads.
        let files: Vec<File> = model
            .clone_shards()?
            .iter()
            .map(reopen_direct)
            .collect::<io::Result<Vec<_>>>()?;
        let alignment: Vec<_> = files.iter().map(Alignment::query).collect();
        let extra = alignment
            .iter()
            .map(|a| a.memory + 2 * a.offset)
            .max()
            .unwrap_or(3 * ALIGN);
        Ok(Self {
            files,
            alignment,
            extra,
        })
    }
}

pub(super) fn reopen_direct(file: &File) -> io::Result<File> {
    File::options()
        .read(true)
        .custom_flags(libc::O_DIRECT)
        .open(format!("/proc/self/fd/{}", file.as_raw_fd()))
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct Alignment {
    memory: usize,
    offset: usize,
}

impl Alignment {
    pub(super) fn query(file: &File) -> Self {
        // SAFETY: AT_EMPTY_PATH queries the open shard. On older kernels
        // or filesystems keep the original 4 KiB layout.
        let mut stat = unsafe { std::mem::zeroed::<libc::statx>() };
        let result = unsafe {
            libc::statx(
                file.as_raw_fd(),
                c"".as_ptr(),
                libc::AT_EMPTY_PATH,
                libc::STATX_DIOALIGN,
                &mut stat,
            )
        };
        if result == 0
            && stat.stx_mask & libc::STATX_DIOALIGN != 0
            && stat.stx_dio_mem_align.is_power_of_two()
            && stat.stx_dio_offset_align.is_power_of_two()
        {
            return Self {
                memory: stat.stx_dio_mem_align as usize,
                offset: stat.stx_dio_offset_align as usize,
            };
        }
        Self {
            memory: ALIGN,
            offset: ALIGN,
        }
    }

    pub(super) fn range(self, part: &RowRead, buffer: &mut [u8]) -> io::Result<Range> {
        let prefix = part.offset as usize % self.offset;
        let start = buffer.as_ptr().align_offset(self.memory);
        let payload = prefix
            .checked_add(part.bytes)
            .ok_or_else(|| io::Error::other("direct read overflow"))?;
        let bytes = payload
            .checked_next_multiple_of(self.offset)
            .filter(|n| *n <= buffer.len().saturating_sub(start))
            .ok_or_else(|| io::Error::other("direct read exceeds slot"))?;
        Ok(Range {
            start,
            bytes,
            offset: part.offset - prefix as u64,
            payload,
            skip: start + prefix,
        })
    }
}

pub(super) struct Range {
    pub(super) start: usize,
    pub(super) bytes: usize,
    pub(super) offset: u64,
    payload: usize,
    pub(super) skip: usize,
}

impl Range {
    pub(super) fn checked_offset(&self, n: usize) -> io::Result<usize> {
        if n < self.payload {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "short direct expert read",
            ));
        }
        Ok(self.skip)
    }
}

#[cfg(feature = "cuda")]
pub(super) fn read(
    files: &[File],
    part: &RowRead,
    buffer: &mut [u8],
    alignment: Alignment,
) -> io::Result<usize> {
    read_file(&files[part.shard], part, buffer, alignment)
}

#[cfg(feature = "hip")]
impl Shards {
    pub(super) fn preload(
        &self,
        part: &RowRead,
        buffer: &mut [u8],
        replica: Option<&File>,
    ) -> io::Result<usize> {
        let alignment = self.alignment[part.shard];
        if let Some(file) = replica
            && let Ok(start) = read_file(file, part, buffer, alignment)
        {
            return Ok(start);
        }
        read_file(&self.files[part.shard], part, buffer, alignment)
    }
}

fn read_file(
    file: &File,
    part: &RowRead,
    buffer: &mut [u8],
    alignment: Alignment,
) -> io::Result<usize> {
    let range = alignment.range(part, buffer)?;
    let target = &mut buffer[range.start..range.start + range.bytes];
    loop {
        match file.read_at(target, range.offset) {
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            result => return range.checked_offset(result?),
        }
    }
}
