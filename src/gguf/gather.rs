//! Batch small, scattered table reads through the page cache. Expert reads
//! use a separate ring and may already be in flight on a worker.
use super::Gguf;
use io_uring::{IoUring, opcode, types};
use std::{fs::File, io, os::fd::AsRawFd, sync::Arc};

const DEPTH: usize = 256;
const MAX_ROW: usize = 512;

pub(crate) struct Gather {
    ring: IoUring,
    scratch: Vec<u8>,
    offsets: Vec<u64>,
    source: Option<Arc<File>>,
    stride: usize,
    pending: usize,
    valid: bool,
}

impl Gather {
    pub(crate) fn new() -> io::Result<Self> {
        Ok(Self {
            ring: IoUring::new(DEPTH as u32)?,
            scratch: vec![0; DEPTH * MAX_ROW],
            offsets: Vec::with_capacity(DEPTH),
            source: None,
            stride: 0,
            pending: 0,
            valid: false,
        })
    }

    fn finish(&mut self) -> io::Result<()> {
        while self.pending > 0 {
            for cqe in self.ring.completion() {
                if cqe.result() != self.stride as i32 {
                    self.valid = false;
                }
                self.pending -= 1;
            }
            if self.pending != 0 {
                match self.ring.submit_and_wait(1) {
                    Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                    result => result?,
                };
            }
        }

        Ok(())
    }

    // Every position in a speculative window has a known table key. Submit
    // the rows together, but don't wait until the first projection needs them.
    pub(crate) fn start(&mut self, model: &Gguf, table: &str, indices: &[u64]) -> io::Result<()> {
        self.queue(model, table, indices)?;
        if self.pending > 0 {
            self.ring.submit()?;
        }
        Ok(())
    }

    fn queue(&mut self, model: &Gguf, table: &str, indices: &[u64]) -> io::Result<()> {
        self.finish()?;
        self.valid = false;
        let tensor = model.tensor(table)?;
        self.stride = tensor.row_bytes as usize;
        if !(1..=MAX_ROW).contains(&self.stride) || !(1..=DEPTH).contains(&indices.len()) {
            return Ok(());
        }
        self.offsets.clear();
        for &row in indices {
            self.offsets
                .push(model.row_location(table, row, self.stride)?.1);
        }
        let file = model.files[tensor.shard].clone();
        let fd = types::Fd(file.as_raw_fd());
        self.source = Some(file);
        for (part, &offset) in self
            .scratch
            .chunks_exact_mut(self.stride)
            .zip(&self.offsets)
        {
            let entry = opcode::Read::new(fd, part.as_mut_ptr(), self.stride as u32)
                .offset(offset)
                .build();
            // SAFETY: each request owns a disjoint row until its CQE. The file
            // and scratch stay alive even when a verification is abandoned.
            unsafe { self.ring.submission().push(&entry) }
                .map_err(|_| io::Error::other("row read queue full"))?;
            self.pending += 1;
        }
        self.valid = true;
        Ok(())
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
        if indices.len() < 8
            || !(1..=MAX_ROW).contains(&stride)
            || indices.len().checked_mul(stride) != Some(output.len())
        {
            return Ok(false);
        }
        self.finish()?;
        // Match by immutable shard and exact byte offsets, never by a token
        // position that could have been reused after rejecting a draft.
        if self.valid
            && self.stride == stride
            && self
                .source
                .as_ref()
                .is_some_and(|f| Arc::ptr_eq(f, &model.files[tensor.shard]))
            && indices.len() <= self.offsets.len()
        {
            let first = tensor.checked_offset(indices[0], stride)?;
            for (i, window) in self.offsets.windows(indices.len()).enumerate() {
                if window[0] == first
                    && window.iter().zip(indices).all(|(&offset, &row)| {
                        tensor
                            .checked_offset(row, stride)
                            .is_ok_and(|at| at == offset)
                    })
                {
                    output.copy_from_slice(&self.scratch[i * stride..][..output.len()]);
                    return Ok(true);
                }
            }
        }
        for (rows, dst) in indices.chunks(DEPTH).zip(output.chunks_mut(stride * DEPTH)) {
            self.queue(model, table, rows)?;
            self.finish()?;
            if !self.valid {
                return Ok(false);
            }
            dst.copy_from_slice(&self.scratch[..dst.len()]);
        }
        self.valid = false;
        Ok(true)
    }
}

impl Drop for Gather {
    fn drop(&mut self) {
        // If the transport fails we cannot prove writes have stopped.
        if self.pending != 0 && self.finish().is_err() {
            std::mem::forget(std::mem::take(&mut self.scratch));
        }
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
            #[cfg(feature = "model-deepseek41")]
            audit: Default::default(),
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
            files: vec![file.into()],
        };
        let mut reader = Gather::new()?;
        let mut rows: Vec<_> = (0..768).map(|i| (i * 37) % 100).collect();
        let mut dst = vec![0; rows.len() * 176];
        for n in [8, 24, 64, 65, 129, 255, 256, 257, 768] {
            let mut expected = vec![0; n * 176];
            model.gather_rows("t", &rows[..n], &mut expected, None)?;
            assert!(reader.read(&model, "t", &rows[..n], &mut dst[..n * 176])?);
            assert_eq!(&dst[..n * 176], expected);
        }
        reader.start(&model, "t", &rows[..96])?;
        let mut expected = vec![0; 24 * 176];
        model.gather_rows("t", &rows[48..72], &mut expected, None)?;
        assert!(reader.read(&model, "t", &rows[48..72], &mut dst[..24 * 176])?);
        assert_eq!(&dst[..24 * 176], expected);
        // Replace an unfinished window, then consume a different sequence.
        reader.start(&model, "t", &rows[..24])?;
        reader.start(&model, "t", &rows[24..48])?;
        assert!(reader.read(&model, "t", &rows[48..72], &mut dst[..24 * 176])?);
        assert_eq!(&dst[..24 * 176], expected);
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
