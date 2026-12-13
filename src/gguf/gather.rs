//! Batch small, scattered table reads through the page cache. Expert reads
//! use a separate ring and may already be in flight on a worker.
use super::Gguf;
use io_uring::{IoUring, opcode, types};
use std::{io, mem::ManuallyDrop, os::fd::AsRawFd};

const DEPTH: usize = 64;
const MAX_ROW: usize = 512;

pub(crate) struct Gather {
    ring: IoUring,
    scratch: Vec<u8>,
}

impl Gather {
    pub(crate) fn new() -> io::Result<Self> {
        Ok(Self {
            ring: IoUring::new(DEPTH as u32)?,
            scratch: vec![0; DEPTH * MAX_ROW],
        })
    }

    /// A false result means the caller must reread the entire batch.
    pub(crate) fn read(
        &mut self,
        model: &Gguf,
        table: &str,
        indices: &[u64],
        output: &mut [u8],
    ) -> io::Result<bool> {
        let tensor = model.tensor(table)?;
        let stride = tensor.row_bytes as usize;
        if self.scratch.is_empty()
            || indices.len() < 8
            || !(1..=MAX_ROW).contains(&stride)
            || indices.len().checked_mul(stride) != Some(output.len())
        {
            return Ok(false);
        }
        let fd = types::Fd(model.files[tensor.shard].as_raw_fd());
        let mut offsets = [0; DEPTH];
        for (rows, dst) in indices.chunks(DEPTH).zip(output.chunks_mut(stride * DEPTH)) {
            for (&row, offset) in rows.iter().zip(&mut offsets) {
                *offset = model.row_location(table, row, stride)?.1;
            }
            // Take ownership before exposing any pointers. On transport failure
            // the kernel may still write to this one allocation. Leave it alive
            // and disable this ring for subsequent calls.
            let mut block = ManuallyDrop::new(std::mem::take(&mut self.scratch));
            for (part, &offset) in block[..dst.len()].chunks_exact_mut(stride).zip(&offsets) {
                let entry = opcode::Read::new(fd, part.as_mut_ptr(), stride as u32)
                    .offset(offset)
                    .build();
                // SAFETY: each request owns a distinct row through completion.
                // The borrowed model keeps the buffered file open during submission.
                unsafe { self.ring.submission().push(&entry) }
                    .map_err(|_| io::Error::other("row read queue full"))?;
            }
            let mut pending = rows.len();
            let mut complete = true;
            while pending > 0 {
                match self.ring.submit_and_wait(1) {
                    Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                    result => result?,
                };
                for cqe in self.ring.completion() {
                    complete &= cqe.result() == stride as i32;
                    pending -= 1;
                }
            }
            self.scratch = ManuallyDrop::into_inner(block);
            if !complete {
                return Ok(false);
            }
            dst.copy_from_slice(&self.scratch[..dst.len()]);
        }
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::{Tensor, TensorType};
    use std::{fs::File, io::Write, os::fd::FromRawFd};

    #[test]
    #[ignore = "requires Linux io_uring"]
    fn scattered_reads_preserve_duplicates_and_drain_short_reads() -> io::Result<()> {
        let fd = unsafe { libc::memfd_create(c"gather".as_ptr(), libc::MFD_CLOEXEC) };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: memfd_create returned a new owned descriptor.
        let mut file = unsafe { File::from_raw_fd(fd) };
        let bytes: Vec<_> = (0..176 * 100 + 13).map(|i| (i % 251) as u8).collect();
        file.write_all(&bytes)?;
        let tensor = Tensor {
            dimensions: vec![256, 100],
            kind: TensorType::Q5K,
            row_bytes: 176,
            bytes: 176 * 100,
            shard: 0,
            offset: 13,
        };
        let model = Gguf {
            metadata: Default::default(),
            tensors: [("t".to_owned(), tensor)].into(),
            files: vec![file],
        };
        let mut reader = Gather::new()?;
        let mut rows: Vec<_> = (0..129).map(|i| (i * 37) % 100).collect();
        let mut dst = vec![0; rows.len() * 176];
        for n in [8, 24, 64, 65, 129] {
            let mut expected = vec![0; n * 176];
            model.gather_rows("t", &rows[..n], &mut expected, None)?;
            assert!(reader.read(&model, "t", &rows[..n], &mut dst[..n * 176])?);
            assert_eq!(&dst[..n * 176], expected);
        }
        rows[23] = 100;
        assert!(reader.read(&model, "t", &rows, &mut dst).is_err());
        rows[23] = 99;
        model.files[0].set_len(176 * 100)?;
        assert!(!reader.read(&model, "t", &rows, &mut dst)?);
        rows.fill(0);
        assert!(reader.read(&model, "t", &rows, &mut dst)?);
        assert!(dst.chunks_exact(176).all(|r| r == &bytes[13..189]));
        Ok(())
    }
}
