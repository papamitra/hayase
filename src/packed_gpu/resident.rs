use std::{collections::BTreeMap, ffi::c_void, io};

use crate::gguf::{Gguf, TensorType, decode_f16};

use super::{Buffer, check, ds_gpu_memory_info, ds_gpu_upload};

pub(super) const ALIGNMENT: usize = 256;
const UPLOAD_CHUNK: usize = 8 << 20;

pub(super) struct ResidentWeights {
    memory: Buffer,
    tensors: BTreeMap<String, ResidentTensor>,
}

struct ResidentTensor {
    offset: usize,
    bytes: usize,
    rounded_bf16: bool,
}

fn round_bf16(bits: u32) -> io::Result<u16> {
    if bits & 0x7f80_0000 == 0x7f80_0000 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "nonfinite BF16 weight",
        ));
    }
    Ok(((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16)
}

// Forward compaction leaves every unread FP32 value intact.
fn round_f32_to_bf16(data: &mut [u8]) -> io::Result<&[u8]> {
    let values = data.len() / 4;
    for i in 0..values {
        let bits = u32::from_le_bytes(data[i * 4..][..4].try_into().expect("FP32 element"));
        data[i * 2..][..2].copy_from_slice(&round_bf16(bits)?.to_le_bytes());
    }
    Ok(&data[..values * 2])
}

fn round_f16_to_bf16(data: &mut [u8]) -> io::Result<&[u8]> {
    for bytes in data.chunks_exact_mut(2) {
        let bits = u16::from_le_bytes(bytes.try_into().expect("FP16 element"));
        bytes.copy_from_slice(&round_bf16(decode_f16(bits).to_bits())?.to_le_bytes());
    }
    Ok(data)
}

impl ResidentWeights {
    pub(super) fn load(
        model: &Gguf,
        names: Vec<&str>,
        mut limit: usize,
        round_bf16: impl Fn(&str) -> bool,
    ) -> io::Result<Option<Self>> {
        if limit == 0 || names.is_empty() {
            return Ok(None);
        }
        let (memory, tensors) = loop {
            let mut end: usize = 0;
            let mut tensors = BTreeMap::new();
            for &name in &names {
                let tensor = model.tensor(name)?;
                let rounded_bf16 =
                    matches!(tensor.kind, TensorType::F16 | TensorType::F32) && round_bf16(name);
                let bytes = usize::try_from(tensor.bytes).map_err(io::Error::other)?
                    / if rounded_bf16 && tensor.kind == TensorType::F32 {
                        2
                    } else {
                        1
                    };
                let Some(offset) = end.checked_next_multiple_of(ALIGNMENT) else {
                    break;
                };
                let Some(next) = offset.checked_add(bytes).filter(|&next| next <= limit) else {
                    continue;
                };
                tensors.insert(
                    name.to_owned(),
                    ResidentTensor {
                        offset,
                        bytes,
                        rounded_bf16,
                    },
                );
                end = next;
            }
            if end == 0 {
                return Ok(None);
            }
            match Buffer::new(end) {
                Ok(memory) => break (memory, tensors),
                Err(error) if error.kind() == io::ErrorKind::OutOfMemory => limit = end / 2,
                Err(error) => return Err(error),
            }
        };
        let mut staging = vec![0; UPLOAD_CHUNK];
        for (name, entry) in &tensors {
            let tensor = model.tensor(name)?;
            let row = usize::try_from(tensor.row_bytes).map_err(io::Error::other)?;
            let size = usize::try_from(tensor.bytes).map_err(io::Error::other)?;
            let chunk = (UPLOAD_CHUNK / row).max(1) * row;
            if staging.len() < chunk {
                staging.resize(chunk, 0);
            }
            for start in (0..size).step_by(chunk) {
                let data = &mut staging[..(size - start).min(chunk)];
                model.read_rows(name, (start / row) as u64, data)?;
                let (data, start) = match (entry.rounded_bf16, tensor.kind) {
                    (true, TensorType::F32) => (round_f32_to_bf16(data)?, start / 2),
                    (true, TensorType::F16) => (round_f16_to_bf16(data)?, start),
                    _ => (&*data, start),
                };
                check("upload resident weights", unsafe {
                    ds_gpu_upload(
                        memory.at(entry.offset + start),
                        data.as_ptr().cast(),
                        data.len(),
                    )
                })?;
            }
        }
        Ok(Some(Self { memory, tensors }))
    }

    pub(super) fn bytes(&self) -> usize {
        self.memory.bytes
    }

    pub(super) fn address(
        &self,
        name: &str,
        first_row: u64,
        row_bytes: u64,
        bytes: usize,
    ) -> Option<*const c_void> {
        self.typed_address(name, first_row, row_bytes, bytes, false)
    }

    #[cfg(feature = "cuda")]
    pub(super) fn take_matrix(
        &mut self,
        name: &str,
        bytes: usize,
    ) -> io::Result<*mut std::ffi::c_void> {
        let entry = self
            .tensors
            .get(name)
            .filter(|m| m.bytes == bytes && !m.rounded_bf16)
            .ok_or_else(|| io::Error::other("expected a complete resident matrix"))?;
        let ptr = self.memory.at(entry.offset);
        self.tensors.remove(name);
        Ok(ptr)
    }

    pub(super) fn rounded_bf16_count(&self) -> usize {
        self.tensors
            .values()
            .filter(|entry| entry.rounded_bf16)
            .count()
    }

    pub(super) fn bf16_address(
        &self,
        name: &str,
        first_row: u64,
        row_bytes: u64,
        bytes: usize,
    ) -> Option<*const c_void> {
        self.typed_address(name, first_row, row_bytes, bytes, true)
    }

    fn typed_address(
        &self,
        name: &str,
        first_row: u64,
        row_bytes: u64,
        bytes: usize,
        rounded_bf16: bool,
    ) -> Option<*const c_void> {
        let entry = self
            .tensors
            .get(name)
            .filter(|entry| entry.rounded_bf16 == rounded_bf16)?;
        let start = usize::try_from(first_row.checked_mul(row_bytes)?).ok()?;
        (start.checked_add(bytes)? <= entry.bytes)
            .then(|| self.memory.at(entry.offset + start).cast_const())
    }
}

pub(super) fn cache_budget(headroom: Option<usize>) -> io::Result<usize> {
    let (mut free, mut total) = (0, 0);
    check("query GPU memory", unsafe {
        ds_gpu_memory_info(&mut free, &mut total)
    })?;
    let headroom = headroom.unwrap_or(total / 20).max(256 << 20);
    #[cfg(feature = "hip")]
    let free = free.saturating_sub(headroom);
    // On GB10 cudaMemGetInfo excludes reclaimable pages of recently read
    // GGUF files. Use Linux's available memory, capped by the cgroup and
    // device capacity. A missing memory estimate disables caching.
    #[cfg(feature = "cuda")]
    let free = total
        .min(host_available())
        .saturating_sub(headroom.max(2 << 30));
    Ok(free)
}

pub(crate) fn host_available() -> usize {
    use std::{fs, path::Path};

    let mut available = fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|info| {
            info.lines()
                .find_map(|line| line.strip_prefix("MemAvailable:"))?
                .split_whitespace()
                .next()?
                .parse::<usize>()
                .ok()?
                .checked_mul(1024)
        })
        .unwrap_or(0);
    let root = Path::new("/sys/fs/cgroup");
    if let Some(path) = super::pressure::group() {
        for dir in path.ancestors().take_while(|d| d.starts_with(root)) {
            let number = |name| {
                fs::read_to_string(dir.join(name))
                    .ok()?
                    .trim()
                    .parse::<usize>()
                    .ok()
            };
            if let Some(used) = number("memory.current") {
                for limit in ["memory.max", "memory.high"].into_iter().filter_map(number) {
                    available = available.min(limit.saturating_sub(used));
                }
            }
        }
    }
    available
}

#[cfg(test)]
mod tests {
    use super::{round_f16_to_bf16, round_f32_to_bf16};

    #[test]
    fn rounds_half_weights_to_bf16_without_changing_row_size() {
        let values = [0x3c04_u16, 0x3c0c, 0x0001, 0x8000, 0x7bff];
        let mut bytes = values
            .into_iter()
            .flat_map(u16::to_le_bytes)
            .collect::<Vec<_>>();
        let expected = [0x3f80_u16, 0x3f82, 0x3380, 0x8000, 0x4780];
        let converted: Vec<_> = round_f16_to_bf16(&mut bytes)
            .unwrap()
            .chunks_exact(2)
            .map(|word| u16::from_le_bytes(word.try_into().unwrap()))
            .collect();
        assert_eq!(converted, expected);
        assert!(round_f16_to_bf16(&mut 0x7c00_u16.to_le_bytes()).is_err());
    }

    #[test]
    fn rounds_model_weights_to_bf16_with_even_ties() {
        let bits = [
            0x3f807fff_u32,
            0x3f808000,
            0x3f808001,
            0xbf818000,
            0x80000000,
        ];
        let mut f32_bytes = bits
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>();
        let expected = [0x3f80_u16, 0x3f80, 0x3f81, 0xbf82, 0x8000];
        let bf16_bytes = expected
            .into_iter()
            .flat_map(u16::to_le_bytes)
            .collect::<Vec<_>>();
        assert_eq!(round_f32_to_bf16(&mut f32_bytes).unwrap(), bf16_bytes);
    }
}
