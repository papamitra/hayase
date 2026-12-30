//! Optional CUDA-only Q4 or lossless split Q6 copies of selected resident Q6_K matrices.
//! With a fixed expert cache, all Q6_K attention windows share one packed layout.
use super::{Buffer, PackedMatvec, ResidentProjection, check};
use crate::gguf::{Gguf, TensorType};
use std::{collections::HashMap, ffi::c_void, io, ptr};

unsafe extern "C" {
    fn ds_cuda_split6(w: *mut c_void, scratch: *mut c_void, blocks: u32) -> i32;
    fn ds_cuda_pack_attention(w: *const c_void, dst: *mut c_void, blocks: u32) -> i32;
    fn ds_cuda_project_split_attention(
        w: *const c_void,
        x: *const c_void,
        y: *mut c_void,
        rows: u32,
        cols: u32,
        n: u32,
        groups: u32,
        second: *mut c_void,
    ) -> i32;
    fn ds_gpu_compact_q6(src: *const c_void, dst: *mut c_void, blocks: u32) -> i32;
    fn ds_gpu_project_q4(
        w: *const c_void,
        x: *const c_void,
        y: *mut c_void,
        second: *mut c_void,
        rows: u32,
        cols: u32,
        groups: u32,
        n: u32,
    ) -> i32;
}

pub(crate) struct Compact {
    split: bool,
    storage: Option<Buffer>,
    offsets: HashMap<usize, usize>,
    draft: Option<usize>,
}

fn layout(bytes: usize) -> io::Result<(u32, usize)> {
    // The conversion kernel uses 32-bit byte offsets within one matrix.
    if bytes == 0 || bytes > u32::MAX as usize || !bytes.is_multiple_of(210) {
        return Err(io::Error::other("invalid Q6_K block count"));
    }
    let blocks = u32::try_from(bytes / 210).map_err(io::Error::other)?;
    Ok((blocks, bytes / 210 * 144))
}

impl Compact {
    // Reserve first so the routed cache can shrink around this allocation.
    pub(crate) fn reserve(
        model: &Gguf,
        names: &[String],
        split: bool,
        in_place: bool,
    ) -> io::Result<Self> {
        let mut total = 0usize;
        for name in names {
            let t = model.tensor(name)?;
            if t.kind != TensorType::Q6K {
                return Err(io::Error::other(format!(
                    "attention packing requires Q6_K for {name}"
                )));
            }
            let (_, size) = layout(t.bytes as usize)?;
            total = total
                .checked_add(if split { t.bytes as usize } else { size })
                .ok_or_else(|| io::Error::other("attention copy size overflow"))?;
        }
        Ok(Self {
            split,
            storage: if split && in_place {
                None
            } else {
                Some(Buffer::new(total)?)
            },
            offsets: HashMap::new(),
            draft: None,
        })
    }
}

impl PackedMatvec {
    pub(crate) fn install_compact(
        &mut self,
        mut plan: Compact,
        model: &Gguf,
        names: &[String],
        draft: Option<&str>,
    ) -> io::Result<()> {
        // In-place matrices must always pass through the packed Q8 paths.
        if plan.storage.is_none()
            && (self.query_q8_input.is_none()
                || !self.q8_attention_output
                || self.dense_q8_input.is_none())
        {
            return Err(io::Error::other("in-place Q6_K needs packed Q8 attention"));
        }
        let resident = self
            .resident
            .as_mut()
            .ok_or_else(|| io::Error::other("attention packing requires resident weights"))?;
        let mut offset = 0;
        for name in names {
            let t = model.tensor(name)?;
            let (blocks, size) = layout(t.bytes as usize)?;
            let src = resident
                .address(name, 0, t.row_bytes, t.bytes as usize)
                .ok_or_else(|| {
                    io::Error::other(format!("attention packing needs resident {name}"))
                })?;
            let size = if plan.split { t.bytes as usize } else { size };
            if let Some(storage) = &plan.storage {
                storage.require("attention copy", offset + size)?;
                check("pack Q6_K projection", unsafe {
                    if plan.split {
                        ds_cuda_pack_attention(src, storage.at(offset), blocks)
                    } else {
                        ds_gpu_compact_q6(src, storage.at(offset), blocks)
                    }
                })?;
            } else {
                self.weights.require("split attention scratch", size)?;
                // Attention already holds these addresses. Remove the GGUF
                // mapping so generic readers never see the changed layout.
                let weights = resident.take_matrix(name, size)?;
                debug_assert_eq!(weights.cast_const(), src);
                check("split Q6_K in place", unsafe {
                    ds_cuda_split6(weights, self.weights.address, blocks)
                })?;
            }
            if Some(name.as_str()) == draft {
                plan.draft = Some(offset);
            } else {
                plan.offsets.insert(src as usize, offset);
            }
            offset += size;
        }
        self.compact = Some(plan);
        Ok(())
    }

    pub(super) fn split_in_place(&self, m: ResidentProjection) -> bool {
        self.compact.as_ref().is_some_and(|p| {
            p.split && p.storage.is_none() && p.offsets.contains_key(&(m.weights as usize))
        })
    }

    pub(super) fn compact_attention(
        &mut self,
        m: ResidentProjection,
        packed: *const c_void,
        output: [*mut c_void; 2],
        columns: usize,
        groups: usize,
        n: usize,
    ) -> io::Result<bool> {
        let Some(plan) = &self.compact else {
            return Ok(false);
        };
        if (n > 6 && plan.storage.is_some()) || m.kind != TensorType::Q6K {
            return Ok(false);
        }
        let Some(&offset) = plan.offsets.get(&(m.weights as usize)) else {
            return Ok(false);
        };
        if columns % 256 != 0 || m.rows % groups != 0 || m.rows * (columns / 256) * 210 != m.bytes {
            return Err(io::Error::other("invalid compact attention shape"));
        }
        let w = plan
            .storage
            .as_ref()
            .map_or(m.weights, |buf| buf.at(offset).cast_const());
        if plan.split {
            if !output[1].is_null() && plan.storage.is_some() {
                return Ok(false);
            }
            if !(m.rows / groups).is_multiple_of(4) {
                if plan.storage.is_none() {
                    return Err(io::Error::other("unsupported split attention rows"));
                }
                return Ok(false);
            }
            self.launch("split attention projection", |_| unsafe {
                ds_cuda_project_split_attention(
                    w,
                    packed,
                    output[0],
                    (m.rows / groups) as u32,
                    columns as u32,
                    n as u32,
                    groups as u32,
                    output[1],
                )
            })?;
            return Ok(true);
        }
        self.launch("compact attention projection", |_| unsafe {
            ds_gpu_project_q4(
                w,
                packed,
                output[0],
                output[1],
                (m.rows / groups) as u32,
                columns as u32,
                groups as u32,
                n as u32,
            )
        })?;
        Ok(true)
    }

    pub(crate) fn compact_draft(
        &mut self,
        input: &[f32],
        columns: usize,
        rows: usize,
    ) -> io::Result<bool> {
        let Some(plan) = &self.compact else {
            return Ok(false);
        };
        let Some(offset) = plan.draft else {
            return Ok(false);
        };
        let n = input.len() / columns;
        if !(1..=6).contains(&n) || input.len() != n * columns {
            return Ok(false);
        }
        let storage = plan
            .storage
            .as_ref()
            .ok_or_else(|| io::Error::other("missing compact draft"))?;
        storage.require("compact draft", offset + rows * (columns / 256) * 144)?;
        let w = storage.at(offset);
        self.output
            .require("compact draft output", n * rows * size_of::<f32>())?;
        self.pack_dense_q8_rows(input)?;
        let packed = self.dense_q8_input.as_ref().expect("packed input").address;
        self.launch("compact draft projection", |gpu| unsafe {
            ds_gpu_project_q4(
                w,
                packed,
                gpu.output.address,
                ptr::null_mut(),
                rows as u32,
                columns as u32,
                1,
                n as u32,
            )
        })?;
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::packed_gpu::{ds_gpu_download, ds_gpu_grouped_dense_q8, ds_gpu_upload};

    #[test]
    fn compact_layout_rejects_partial_blocks() {
        assert!(layout(0).is_err());
        assert!(layout(209).is_err());
        assert!(layout(210 * 25_000_000).is_err());
        assert_eq!(layout(420).unwrap(), (2, 288));
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn compact_q4_exact_grid() -> io::Result<()> {
        // Exercise both a single block and the odd, five-block Q query rank.
        for blocks in [1, 5] {
            check_grid(blocks)?;
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires the configured GPU"]
    fn split_attention_matches_every_prompt_and_verification_width() -> io::Result<()> {
        const GROUPS: usize = 2;
        const ROWS: usize = 32;
        const WIDTH: usize = ROWS * GROUPS;
        const N: usize = 32;
        for blocks in [1usize, 5, 32] {
            let columns = blocks * 256;
            let mut src = vec![0u8; WIDTH * blocks * 210];
            // Exercise all six code bits as well as positive and negative scales.
            for (i, b) in src.chunks_exact_mut(210).enumerate() {
                for (j, v) in b[..208].iter_mut().enumerate() {
                    *v = (i * 73 + j * 39 + 11) as u8;
                }
                b[208..].copy_from_slice(&(0x1c00u16 + (i % 1024) as u16).to_le_bytes());
            }
            let inputs: Vec<_> = (0..N * GROUPS * columns)
                .map(|i| (i * 73 % 255) as f32 - 127.)
                .collect();
            let mut gpu = PackedMatvec::new(src.len(), inputs.len(), N * WIDTH)?;
            gpu.reserve_dense_q8_input(inputs.len())?;
            gpu.pack_dense_q8_rows(&inputs)?;
            let x = gpu.dense_q8_input.as_ref().unwrap();
            let w = Buffer::new(src.len())?;
            check("upload Q6_K", unsafe {
                ds_gpu_upload(w.address, src.as_ptr().cast(), src.len())
            })?;
            for i in 0..N {
                check("project standard Q6_K", unsafe {
                    ds_gpu_grouped_dense_q8(
                        TensorType::Q6K as u32,
                        w.address,
                        x.at(i * blocks * 8 * GROUPS * 36),
                        gpu.output.at(i * WIDTH * 4),
                        ROWS as u32,
                        columns as u32,
                        GROUPS as u32,
                    )
                })?;
            }
            let mut expected = [0u32; N * WIDTH];
            check("read reference", unsafe {
                ds_gpu_download(
                    expected.as_mut_ptr().cast(),
                    gpu.output.address,
                    expected.len() * 4,
                )
            })?;
            check("split Q6_K in place", unsafe {
                ds_cuda_split6(w.address, gpu.weights.address, (src.len() / 210) as u32)
            })?;
            for n in 1..=N {
                // Put the second row in a disjoint region for the two-output API.
                let out = Buffer::new((N + 1) * WIDTH * 4)?;
                let second = if n == 2 {
                    out.at(N * WIDTH * 4)
                } else {
                    ptr::null_mut()
                };
                check("project split Q6_K", unsafe {
                    ds_cuda_project_split_attention(
                        w.address,
                        x.address,
                        out.address,
                        ROWS as u32,
                        columns as u32,
                        n as u32,
                        GROUPS as u32,
                        second,
                    )
                })?;
                let mut actual = [0u32; N * WIDTH];
                check("read split", unsafe {
                    ds_gpu_download(actual.as_mut_ptr().cast(), out.address, n * WIDTH * 4)
                })?;
                if n == 2 {
                    check("read second row", unsafe {
                        ds_gpu_download(actual[WIDTH..].as_mut_ptr().cast(), second, WIDTH * 4)
                    })?;
                }
                assert_eq!(
                    actual[..n * WIDTH],
                    expected[..n * WIDTH],
                    "blocks={blocks}, n={n}"
                );
            }
        }
        Ok(())
    }

    fn check_grid(blocks: usize) -> io::Result<()> {
        let columns = blocks * 256;
        // Every group contains the entire signed grid (-7..=8), with
        // zero scales in one row. Q4 can represent these weights exactly.
        let mut src = vec![0u8; 8 * blocks * 210];
        for (row, b) in src.chunks_exact_mut(210).enumerate() {
            for i in 0..256 {
                let code = (25 + (i + row) % 16) as u8;
                let g = i / 32 % 4;
                b[i / 128 * 64 + g % 2 * 32 + i % 32] |= (code & 15) << (g / 2 * 4);
                b[128 + i / 128 * 32 + i % 32] |= (code >> 4) << (g * 2);
            }
            b[192..208].fill(row as u8);
            b[208..].copy_from_slice(&0x3c00u16.to_le_bytes());
        }
        let q6 = Buffer::new(src.len())?;
        let q4 = Buffer::new(8 * blocks * 144)?;
        check("upload synthetic Q6_K", unsafe {
            ds_gpu_upload(q6.address, src.as_ptr().cast(), src.len())
        })?;
        check("pack synthetic Q4", unsafe {
            ds_gpu_compact_q6(q6.address, q4.address, (8 * blocks) as u32)
        })?;
        let inputs: Vec<_> = (0..2 * columns * 6)
            .map(|i| (i * 73 % 255) as f32 - 127.0)
            .collect();
        let mut gpu = PackedMatvec::new(4, inputs.len(), 48)?;
        gpu.reserve_dense_q8_input(inputs.len())?;
        gpu.pack_dense_q8_rows(&inputs)?;
        let x = gpu.dense_q8_input.as_ref().unwrap();
        let mut expected = [0f32; 48];
        for i in 0..6 {
            check("reference Q6_K", unsafe {
                ds_gpu_grouped_dense_q8(
                    TensorType::Q6K as u32,
                    q6.address,
                    x.at(i * blocks * 16 * 36),
                    gpu.output.at(i * 8 * 4),
                    4,
                    columns as u32,
                    2,
                )
            })?;
        }
        check("read reference", unsafe {
            ds_gpu_download(expected.as_mut_ptr().cast(), gpu.output.address, 192)
        })?;
        assert!(expected.iter().any(|&v| v != 0.));
        let split = Buffer::new(src.len())?;
        check("split Q6_K", unsafe {
            ds_cuda_pack_attention(q6.address, split.address, (8 * blocks) as u32)
        })?;
        for n in 1..=6 {
            let out = Buffer::new(192)?;
            let second = if n == 2 { out.at(32) } else { ptr::null_mut() };
            check("project compact window", unsafe {
                ds_gpu_project_q4(
                    q4.address,
                    x.address,
                    out.address,
                    second,
                    4,
                    columns as u32,
                    2,
                    n as u32,
                )
            })?;
            let mut actual = [0f32; 48];
            check("read compact", unsafe {
                ds_gpu_download(actual.as_mut_ptr().cast(), out.address, n * 32)
            })?;
            assert_eq!(actual[..n * 8], expected[..n * 8]);
            let split_out = Buffer::new(192)?;
            check("project split groups", unsafe {
                ds_cuda_project_split_attention(
                    split.address,
                    x.address,
                    split_out.address,
                    4,
                    columns as u32,
                    n as u32,
                    2,
                    ptr::null_mut(),
                )
            })?;
            let mut bits = [0u32; 48];
            check("read split groups", unsafe {
                ds_gpu_download(bits.as_mut_ptr().cast(), split_out.address, n * 32)
            })?;
            assert_eq!(bits[..n * 8], expected.map(f32::to_bits)[..n * 8]);
        }
        Ok(())
    }
}
