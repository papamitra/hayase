//! CUDA-only, fixed placement for IQ1_S / IQ2_XXS MoE blocks. The
//! reduction order belongs to the model. This module owns byte counts,
//! device offsets and staging for the selected 5120 x 2304 layout.
use super::{Claim, Layout};
use crate::gguf::{Gguf, TensorType};
use crate::packed_gpu::{Buffer, MAX_Q8_BATCH, check};
use std::{ffi::c_void, io};

const BLOCKS: usize = 5120 * 2304 / 256;
const SLOT: usize = BLOCKS * 3 * 66;
// Two f32 arrays followed by a permutation of the 288 neuron groups.
const STATS: usize = 2 * 2304 * 4 + 512;
const SCRATCH: usize = MAX_Q8_BATCH * SLOT + STATS;

unsafe extern "C" {
    fn ds_gpu_cold_iq(
        input: *const *mut c_void,
        output: *const *mut c_void,
        stats: *mut c_void,
        gate: u32,
        down: u32,
        eighths: u32,
    ) -> i32;
}

#[derive(Clone, Copy, Default)]
struct Entry {
    // Stored GGUF blocks unless eighths is 1 or 2.
    eighths: u8,
    offsets: [usize; 3],
}

pub(super) struct Plan {
    entries: Vec<Entry>,
    scratch: usize,
    pub(super) counts: [usize; 2],
}

fn stored(sizes: [usize; 3], eighths: u8) -> [usize; 3] {
    if eighths == 0 {
        return sizes;
    }
    let [g, u, d] = sizes;
    let n = usize::from(eighths);
    let bytes = if d == 50 * BLOCKS { 2 } else { 3 };
    [g / 8 * n, u / 8 * n, 512 + BLOCKS * (2 + 4 * n * bytes)]
}

impl Plan {
    pub(super) fn validate(model: &Gguf, names: &[[&str; 3]]) -> io::Result<()> {
        // The CUDA kernels operate on a fixed tile geometry. A matching
        // byte count alone does not verify matrix orientation or type.
        for layer in names {
            for (i, &name) in layer.iter().enumerate() {
                let m = model.tensor(name)?;
                let dims = if i == 2 {
                    [2304, 5120, 384]
                } else {
                    [5120, 2304, 384]
                };
                if m.dimensions.as_slice() != dims
                    || !matches!(m.kind, TensorType::Iq1S | TensorType::Iq2Xxs)
                {
                    return Err(io::Error::other(
                        "compact cold experts require 5120 x 2304 IQ1_S or IQ2_XXS blocks",
                    ));
                }
            }
        }
        Ok(())
    }

    pub(super) fn build(layers: &[Layout], steps: &[u8], budget: usize) -> io::Result<Self> {
        let mut entries = vec![Entry::default(); layers.len() * 384];
        let mut bytes = SCRATCH;
        for l in layers {
            let [g, u, d] = l.sizes;
            if l.experts != 384
                || g != u
                || g > d
                || [g, d].iter().any(|&b| b != 50 * BLOCKS && b != 66 * BLOCKS)
            {
                return Err(io::Error::other("incompatible IQ expert layout"));
            }
            bytes += l.sizes.iter().sum::<usize>() * l.experts;
        }
        let mut counts = [0usize; 2];
        for pair in steps.chunks_exact(2) {
            if bytes <= budget {
                break;
            }
            let step = u16::from_le_bytes([pair[0], pair[1]]);
            let i = usize::from(step & 0x7fff);
            let next = 1 + (step >> 15) as u8;
            let entry = entries
                .get_mut(i)
                .ok_or_else(|| io::Error::other("invalid cold expert ID"))?;
            let prev = entry.eighths;
            if prev != 0 {
                if next >= prev {
                    return Err(io::Error::other("invalid cold expert step"));
                }
                counts[usize::from(prev - 1)] -= 1;
            }
            let shape = layers[i / 384].sizes;
            bytes -= stored(shape, prev).iter().sum::<usize>()
                - stored(shape, next).iter().sum::<usize>();
            counts[usize::from(next - 1)] += 1;
            entry.eighths = next;
        }
        // Keep at least the same fraction of untouched experts as the
        // resident-only guard. Do not hide low memory behind more pruning.
        if bytes > budget || (counts[0] + counts[1]) * 5 > entries.len() {
            return Err(io::Error::other(
                "not enough space for compact cold experts with 80% unmodified",
            ));
        }
        let mut cursor = 0;
        for (i, e) in entries.iter_mut().enumerate() {
            let sizes = stored(layers[i / 384].sizes, e.eighths);
            for (offset, n) in e.offsets.iter_mut().zip(sizes) {
                *offset = cursor;
                cursor += n;
            }
        }
        debug_assert_eq!(cursor + SCRATCH, bytes);
        Ok(Self {
            entries,
            scratch: cursor,
            counts,
        })
    }

    pub(super) fn is_compact(&self, layer: usize, id: usize) -> bool {
        self.entries[layer * 384 + id].eighths != 0
    }

    pub(super) fn bytes(&self) -> usize {
        self.scratch + SCRATCH
    }

    pub(super) fn storage(
        &self,
        buf: &Buffer,
        layer: usize,
        id: usize,
    ) -> ([*mut c_void; 3], Option<Slot>) {
        let entry = self.entries[layer * 384 + id];
        let packed = entry.offsets.map(|o| buf.at(o));
        let cold = (entry.eighths > 0).then(|| Slot {
            workspace: buf.at(self.scratch),
            eighths: entry.eighths,
        });
        (packed, cold)
    }
}

// A claim issued for a compressed slot must be materialized before use.
// A batch has a distinct full-sized scratch slot per index. Upload,
// packing, expansion and consumption use the same compute stream.
#[derive(Clone, Copy)]
pub(super) struct Slot {
    workspace: *mut c_void,
    eighths: u8,
}

impl Claim {
    pub(in crate::packed_gpu) fn raw_slot(mut self, index: usize) -> io::Result<Self> {
        if let Some(cold) = self.cold {
            if index >= MAX_Q8_BATCH {
                return Err(io::Error::other("cold expert batch limit exceeded"));
            }
            let mut offset = index * SLOT;
            for i in 0..3 {
                self.addresses[i] = cold.workspace.wrapping_byte_add(offset);
                offset += self.sizes[i];
            }
            // Reuse is ordered on the compute stream.
            self.copy_safe = false;
        }
        Ok(self)
    }

    pub(in crate::packed_gpu) fn pack(self, raw: Claim) -> io::Result<()> {
        if let Some(cold) = self.cold {
            let stats = cold.workspace.wrapping_byte_add(MAX_Q8_BATCH * SLOT);
            check("pack cold expert", unsafe {
                ds_gpu_cold_iq(
                    raw.addresses.as_ptr(),
                    self.addresses.as_ptr(),
                    stats,
                    (self.sizes[0] / BLOCKS) as u32,
                    (self.sizes[2] / BLOCKS) as u32,
                    cold.eighths.into(),
                )
            })?;
        }
        Ok(())
    }

    pub(in crate::packed_gpu) fn expand(self, index: usize) -> io::Result<Self> {
        let Some(cold) = self.cold else {
            return Ok(self);
        };
        if !self.hit {
            return Err(io::Error::other("cold expert missing from fixed cache"));
        }
        let raw = self.raw_slot(index)?;
        check("expand cold expert", unsafe {
            ds_gpu_cold_iq(
                self.addresses.as_ptr(),
                raw.addresses.as_ptr(),
                std::ptr::null_mut(),
                (self.sizes[0] / BLOCKS) as u32,
                (self.sizes[2] / BLOCKS) as u32,
                cold.eighths.into(),
            )
        })?;
        Ok(raw)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    fn layout(g: usize, d: usize) -> Layout {
        Layout {
            sizes: [g * BLOCKS, g * BLOCKS, d * BLOCKS],
            offsets: [0, g * BLOCKS, 2 * g * BLOCKS],
            stride: (2 * g + d) * BLOCKS,
            experts: 384,
        }
    }

    #[test]
    fn cold_offsets_cover_storage_once_and_reserve_scratch() {
        let layers = [layout(50, 50), layout(50, 66), layout(66, 66)];
        let total = layers.iter().map(|l| l.stride * 384).sum::<usize>() + SCRATCH;
        let steps: Vec<_> = [0x8000u16, 384, 768]
            .into_iter()
            .flat_map(u16::to_le_bytes)
            .collect();
        let plan = Plan::build(&layers, &steps, total - 2 * layers[0].stride).unwrap();
        assert_eq!(plan.counts, [2, 1]);
        let mut pos = 0;
        for (i, entry) in plan.entries.iter().enumerate() {
            let sizes = stored(layers[i / 384].sizes, entry.eighths);
            for (offset, bytes) in entry.offsets.iter().zip(sizes) {
                assert_eq!(*offset, pos);
                assert_eq!(pos % 256, 0);
                pos += bytes;
            }
        }
        assert_eq!(pos + SCRATCH, plan.bytes());
        assert!(plan.bytes() <= total - 2 * layers[0].stride);
    }

    #[test]
    fn cold_plan_rejects_invalid_steps_and_low_memory() {
        let layers = [layout(50, 50)];
        let total = layers[0].stride * 384 + SCRATCH;
        assert!(Plan::build(&layers, &384u16.to_le_bytes(), total - 1).is_err());
        assert!(Plan::build(&layers, &[0; 4], total - 2 * layers[0].stride).is_err());
        let steps: Vec<_> = (0..384u16).flat_map(u16::to_le_bytes).collect();
        assert!(Plan::build(&layers, &steps, total - 90 * layers[0].stride).is_err());
        assert!(Plan::build(&[layout(51, 66)], &steps, total).is_err());
        assert!(Plan::build(&[layout(66, 50)], &steps, total).is_err());
        assert!(Plan::build(&layers, &steps, 0).is_err());
    }
    // Even tiles tie every group. Odd tiles favor scattered groups so we
    // also test a mixture of kept and discarded lanes in the same quartet.
    #[test]
    #[ignore = "requires the configured GPU"]
    fn pack_and_restore_selected_iq_groups() -> io::Result<()> {
        use crate::packed_gpu::{ds_gpu_download, ds_gpu_upload};
        let raw = Buffer::new(SLOT)?;
        let compact = Buffer::new(SLOT)?;
        let dest = Buffer::new(SLOT)?;
        let stats = Buffer::new(STATS)?;
        let rank = |tile: usize, group: usize| {
            if tile % 2 == 0 {
                group
            } else {
                (group * 11 + tile * 3) % 32
            }
        };
        for (g, d) in [(50, 50), (50, 66), (66, 66)] {
            let layout = layout(g, d);
            let src = layout.offsets.map(|n| raw.at(n));
            let packed = layout.offsets.map(|n| compact.at(n));
            let out = layout.offsets.map(|n| dest.at(n));
            let mut input = vec![0x55u8; layout.stride];
            for (i, bytes) in [g, g, d].into_iter().enumerate() {
                for (index, block) in input[layout.offsets[i]..][..layout.sizes[i]]
                    .chunks_exact_mut(bytes)
                    .enumerate()
                {
                    let group = index / (20 * 8);
                    let scale: u16 = if i == 2 || group / 32 % 2 == 0 {
                        0x2400
                    } else {
                        match rank(group / 32, group % 32) {
                            0..=3 => 0x3c00,
                            4..=7 => 0x3000,
                            _ => 0x2400,
                        }
                    };
                    block[..2].copy_from_slice(&scale.to_le_bytes());
                    // Every lane has a low code of 0x55 and high bits of 1.
                    for group in 0..8 {
                        if bytes == 50 {
                            block[34 + group * 2..][..2].copy_from_slice(&0x5249u16.to_le_bytes());
                        } else {
                            block[6 + group * 8..][..4]
                                .copy_from_slice(&0x50204081u32.to_le_bytes());
                        }
                    }
                }
            }
            check("upload cold test", unsafe {
                ds_gpu_upload(raw.address, input.as_ptr().cast(), input.len())
            })?;
            for k in [1usize, 2] {
                check("pack cold test", unsafe {
                    ds_gpu_cold_iq(
                        src.as_ptr(),
                        packed.as_ptr(),
                        stats.address,
                        g as u32,
                        d as u32,
                        k as u32,
                    )
                })?;
                check("restore cold test", unsafe {
                    ds_gpu_cold_iq(
                        packed.as_ptr(),
                        out.as_ptr(),
                        std::ptr::null_mut(),
                        g as u32,
                        d as u32,
                        k as u32,
                    )
                })?;
                let mut restored = vec![0u8; input.len()];
                check("download cold test", unsafe {
                    ds_gpu_download(restored.as_mut_ptr().cast(), dest.address, restored.len())
                })?;
                // Each group of four codes shares the upper auxiliary nibble.
                let mut expected = input.clone();
                for i in 0..2 {
                    for (idx, group) in expected[layout.offsets[i]..][..layout.sizes[i]]
                        .chunks_exact_mut(8 * 20 * g)
                        .enumerate()
                    {
                        if rank(idx / 32, idx % 32) >= 4 * k {
                            group.fill(0);
                        }
                    }
                }
                let bits = if d == 50 { 3 } else { 7 };
                for (idx, block) in expected[layout.offsets[2]..]
                    .chunks_exact_mut(d)
                    .enumerate()
                {
                    for a in 0..8 {
                        let mut high = 0u32;
                        for b in 0..4 {
                            let group = 4 * a + b;
                            if rank(idx % 9, group) < 4 * k {
                                high |= 1 << (bits * b);
                                high |= 5 << (bits * 4);
                            } else {
                                block[2 + if d == 50 { group } else { 8 * a + b }] = 0;
                            }
                        }
                        let (pos, size) = if d == 50 {
                            (34 + a * 2, 2)
                        } else {
                            (6 + a * 8, 4)
                        };
                        block[pos..][..size].copy_from_slice(&high.to_le_bytes()[..size]);
                    }
                }
                assert!(restored == expected, "cold layout {g}/{d}, keep {k}/8");
            }
        }
        Ok(())
    }
}
