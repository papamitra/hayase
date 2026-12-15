// APRO-MoE inspired this split of IQ blocks. https://arxiv.org/abs/2612.16084
// Experimental tier for disk-only IQ experts. Keep scales and signs in
// memory. Refinements are the original magnitude indices, never a second
// quantization. Reassemble packed bytes; only the GPU evaluates codebooks.
use super::{Claim, PackedMatvec, check, ds_gpu_upload, resident::host_available};
use crate::gguf::{Gguf, TensorType};
use std::{
    collections::HashMap,
    fs::{File, OpenOptions},
    io::{self, Write},
    os::unix::fs::{FileExt, OpenOptionsExt},
};

#[derive(Clone, Copy, Debug)]
enum Format {
    Xxs,
    Three,
    Small,
}
impl Format {
    fn from(kind: TensorType) -> Option<Self> {
        match kind {
            TensorType::Iq2Xxs => Some(Self::Xxs),
            TensorType::Iq3Xxs => Some(Self::Three),
            TensorType::Iq2S => Some(Self::Small),
            _ => None,
        }
    }
    fn widths(self) -> (usize, usize) {
        match self {
            Self::Xxs => (34, 32),
            Self::Three => (34, 64),
            Self::Small => (42, 40),
        }
    }
    fn split(self, block: &[u8], base: &mut [u8], extra: &mut [u8]) {
        base[..2].copy_from_slice(&block[..2]);
        match self {
            Self::Xxs => {
                for i in 0..8 {
                    let at = 2 + i * 8;
                    extra[4 * i..4 * i + 4].copy_from_slice(&block[at..at + 4]);
                    base[2 + 4 * i..6 + 4 * i].copy_from_slice(&block[at + 4..at + 8]);
                }
            }
            Self::Three => {
                extra.copy_from_slice(&block[2..66]);
                base[2..].copy_from_slice(&block[66..]);
            }
            Self::Small => {
                extra[..32].copy_from_slice(&block[2..34]);
                extra[32..].copy_from_slice(&block[66..74]);
                base[2..34].copy_from_slice(&block[34..66]);
                base[34..].copy_from_slice(&block[74..]);
            }
        }
    }
    fn join(self, base: &[u8], extra: &[u8], block: &mut [u8]) {
        block[..2].copy_from_slice(&base[..2]);
        match self {
            Self::Xxs => {
                for i in 0..8 {
                    let at = 2 + i * 8;
                    block[at..at + 4].copy_from_slice(&extra[i * 4..i * 4 + 4]);
                    block[at + 4..at + 8].copy_from_slice(&base[2 + 4 * i..6 + 4 * i]);
                }
            }
            Self::Three => {
                block[2..66].copy_from_slice(extra);
                block[66..].copy_from_slice(&base[2..]);
            }
            Self::Small => {
                block[2..34].copy_from_slice(&extra[..32]);
                block[66..74].copy_from_slice(&extra[32..]);
                block[34..66].copy_from_slice(&base[2..34]);
                block[74..].copy_from_slice(&base[34..]);
            }
        }
    }
}
struct Matrix {
    format: Format,
    base: Vec<u8>,
    offset: u64,
    size: usize,
}
struct Entry {
    matrices: [Matrix; 3],
    importance: f32,
}
type Route = (usize, usize);
pub(super) struct Tier {
    file: File,
    slots: HashMap<Route, Entry>,
    packed: Vec<u8>,
    extra: Vec<u8>,
    // Number of base-only uses, upgrades and refinement bytes read.
    stats: [u64; 3],
}
fn buffer(n: usize) -> io::Result<Vec<u8>> {
    let mut v = Vec::new();
    v.try_reserve_exact(n)
        .map_err(|_| io::Error::from(io::ErrorKind::OutOfMemory))?;
    v.resize(n, 0);
    Ok(v)
}
impl Tier {
    pub(super) fn contains(&self, r: Route) -> bool {
        self.slots.contains_key(&r)
    }
    pub(super) fn upload(&mut self, claim: Claim, mass: f32) -> io::Result<bool> {
        let entry = self.slots.get_mut(&claim.route()).unwrap();
        entry.importance = 0.75 * entry.importance + mass;
        // Upgrade high-impact routes and repeated low-impact hits. Code zero
        // gives uniform nonzero magnitudes for all supported IQ grids.
        let upgrade = entry.importance >= 0.15;
        for (j, m) in entry.matrices.iter().enumerate() {
            if m.size != claim.sizes[j] {
                return Err(io::Error::other("adaptive IQ size mismatch"));
            }
            let (a, b) = m.format.widths();
            let n = m.size / (a + b);
            let extra = &mut self.extra[..n * b];
            if upgrade {
                self.file.read_exact_at(extra, m.offset)?;
                self.stats[2] += extra.len() as u64;
            } else {
                extra.fill(0);
            }
            let packed = &mut self.packed[..m.size];
            for ((block, signs), indices) in packed
                .chunks_exact_mut(a + b)
                .zip(m.base.chunks_exact(a))
                .zip(extra.chunks_exact(b))
            {
                m.format.join(signs, indices, block);
            }
            check("upload packed adaptive IQ", unsafe {
                ds_gpu_upload(claim.addresses[j], packed.as_ptr().cast(), packed.len())
            })?;
        }
        self.stats[usize::from(upgrade)] += 1;
        Ok(upgrade)
    }
}
impl PackedMatvec {
    pub(crate) fn iq_stats(&self) -> [u64; 3] {
        self.iq_tier.as_ref().map_or([0; 3], |t| t.stats)
    }
    pub(super) fn tiered(&self, r: Route) -> bool {
        self.iq_tier.as_ref().is_some_and(|t| t.contains(r))
    }
    pub(crate) fn enable_iq_tier(
        &mut self,
        model: &Gguf,
        names: &[[String; 3]],
        counts: &[Vec<u32>],
        limit: usize,
    ) -> io::Result<()> {
        let cache = self
            .routed
            .as_ref()
            .ok_or_else(|| io::Error::other("adaptive IQ needs routed cache"))?;
        let mut budget = limit.min(host_available().saturating_sub(4 << 30) / 2);
        let mut choices = Vec::new();
        let mut largest = 0;
        for (layer, group) in names.iter().enumerate() {
            let mut formats = [Format::Xxs; 3];
            let mut rows = [0; 3];
            for (i, name) in group.iter().enumerate() {
                let tensor = model.tensor(name)?;
                let Some(format) = Format::from(tensor.kind) else {
                    break;
                };
                formats[i] = format;
                rows[i] = tensor.dimensions[1];
            }
            if rows.contains(&0) {
                continue;
            }
            for (id, &frequency) in counts[layer].iter().enumerate() {
                let Some(sizes) = cache.missing_sizes(layer, id) else {
                    continue;
                };
                if self.has_cached_expert((layer, id)) {
                    continue;
                }
                largest = largest.max(*sizes.iter().max().unwrap());
                choices.push((frequency, (layer, id), formats, rows, sizes));
            }
        }
        if largest == 0 || budget <= largest * 2 {
            return Err(io::Error::other(
                "no space or compatible disk-only IQ experts",
            ));
        }
        budget -= largest * 2;
        let mut tier = Tier {
            file: OpenOptions::new()
                .read(true)
                .write(true)
                .custom_flags(libc::O_TMPFILE)
                .mode(0o600)
                .open(std::env::temp_dir())?,
            slots: HashMap::new(),
            packed: buffer(largest)?,
            extra: buffer(largest)?,
            stats: [0; 3],
        };
        choices.sort_by_key(|&(freq, route, ..)| (std::cmp::Reverse(freq), route));
        let mut offset = 0;
        'next: for (_, route @ (layer, id), formats, rows, sizes) in choices {
            let mut matrices = Vec::new();
            for i in 0..3 {
                let format = formats[i];
                let (a, b) = format.widths();
                let size = sizes[i];
                if !size.is_multiple_of(a + b) {
                    return Err(io::Error::other("invalid adaptive IQ block size"));
                }
                let n = size / (a + b);
                if n * a > budget {
                    break 'next;
                }
                let Ok(base) = buffer(n * a) else { break 'next };
                budget -= base.len();
                matrices.push(Matrix {
                    format,
                    base,
                    offset,
                    size,
                });
                offset += (b * n) as u64;
            }
            for (i, m) in matrices.iter_mut().enumerate() {
                let (a, b) = m.format.widths();
                let packed = &mut tier.packed[..m.size];
                model.read_rows(&names[layer][i], id as u64 * rows[i], packed)?;
                let extra = &mut tier.extra[..m.size / (a + b) * b];
                for ((block, signs), indices) in packed
                    .chunks_exact(a + b)
                    .zip(m.base.chunks_exact_mut(a))
                    .zip(extra.chunks_exact_mut(b))
                {
                    m.format.split(block, signs, indices);
                }
                tier.file.write_all(extra)?;
            }
            tier.slots.insert(
                route,
                Entry {
                    matrices: matrices.try_into().ok().unwrap(),
                    importance: 0.,
                },
            );
        }
        if tier.slots.is_empty() {
            return Err(io::Error::other("adaptive IQ cache too small"));
        }
        tier.file.sync_data()?;
        self.iq_tier = Some(tier);
        Ok(())
    }
}
#[test]
fn upgrades_recover_native_codes_and_base_preserves_signs() {
    for f in [Format::Xxs, Format::Three, Format::Small] {
        let (a, b) = f.widths();
        let mut base = vec![0; a];
        let mut extra = vec![0; b];
        for seed in 0..256 {
            let original = (0..a + b)
                .map(|i| (seed + 71 * i) as u8)
                .collect::<Vec<_>>();
            f.split(&original, &mut base, &mut extra);
            let mut out = vec![0; a + b];
            f.join(&base, &extra, &mut out);
            assert_eq!(original, out);
            f.join(&base, &vec![0; b], &mut out);
            let mut signs = vec![0; a];
            f.split(&out, &mut signs, &mut extra);
            assert_eq!(signs, base);
            assert_eq!(extra, vec![0; b]);
        }
    }
}
