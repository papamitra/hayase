//! Little-endian GGUF v3 index and bounded reads of packed tensor data.
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{self, BufReader, Read, Seek};
use std::os::unix::fs::FileExt;
use std::path::Path;

#[cfg(all(feature = "packed-gguf", any(feature = "hip", feature = "cuda")))]
pub(crate) mod gather;

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
#[repr(u32)]
pub enum TensorType {
    F32 = 0,
    F16 = 1,
    Q8_0 = 8,
    Q2K = 10,
    Q4K = 12,
    Q5K = 13,
    Q6K = 14,
    Iq2Xxs = 16,
    Iq2Xs = 17,
    Iq3Xxs = 18,
    Iq1S = 19,
    Iq4Nl = 20,
    Iq2S = 22,
    Iq1M = 29,
    Bf16 = 30,
    MxFp4 = 39,
}

impl TensorType {
    fn from_id(id: u32) -> io::Result<Self> {
        Ok(match id {
            0 => Self::F32,
            1 => Self::F16,
            8 => Self::Q8_0,
            10 => Self::Q2K,
            12 => Self::Q4K,
            13 => Self::Q5K,
            14 => Self::Q6K,
            16 => Self::Iq2Xxs,
            17 => Self::Iq2Xs,
            18 => Self::Iq3Xxs,
            19 => Self::Iq1S,
            20 => Self::Iq4Nl,
            22 => Self::Iq2S,
            29 => Self::Iq1M,
            30 => Self::Bf16,
            39 => Self::MxFp4,
            _ => return Err(invalid(format!("unsupported GGUF tensor type {id}"))),
        })
    }

    pub fn block(self) -> (u64, u64) {
        match self {
            Self::F32 => (1, 4),
            Self::F16 | Self::Bf16 => (1, 2),
            Self::Q8_0 => (32, 34),
            Self::Q2K => (256, 84),
            Self::Q4K => (256, 144),
            Self::Q5K => (256, 176),
            Self::Q6K => (256, 210),
            Self::Iq1S => (256, 50),
            Self::Iq1M => (256, 56),
            Self::MxFp4 => (32, 17),
            Self::Iq4Nl => (32, 18),
            Self::Iq2Xxs => (256, 66),
            Self::Iq2Xs => (256, 74),
            Self::Iq2S => (256, 82),
            Self::Iq3Xxs => (256, 98),
        }
    }
}

#[derive(Debug)]
pub enum Value {
    Unsigned(u64),
    Signed(i64),
    Float(f64),
    Bool(bool),
    String(Vec<u8>),
    Array(Vec<Value>),
}

impl Value {
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Self::Unsigned(n) => Some(*n),
            Self::Signed(n) => (*n).try_into().ok(),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(bytes) => std::str::from_utf8(bytes).ok(),
            _ => None,
        }
    }
}

#[cfg(all(feature = "model-deepseek41", any(feature = "hip", feature = "cuda")))]
/// Counts logical GGUF byte requests before buffering, alignment and retries.
/// Can also forbid reads once a caller has finished preloading a tensor set.
#[derive(Default)]
pub(crate) struct RowAudit {
    bytes: std::sync::atomic::AtomicU64,
    sealed: bool,
}

#[cfg(all(feature = "model-deepseek41", any(feature = "hip", feature = "cuda")))]
impl RowAudit {
    pub(crate) fn take_bytes(&self) -> u64 {
        self.bytes.swap(0, std::sync::atomic::Ordering::Relaxed)
    }
}

pub struct Tensor {
    #[cfg(all(feature = "model-deepseek41", any(feature = "hip", feature = "cuda")))]
    audit: std::sync::OnceLock<std::sync::Arc<RowAudit>>,
    pub dimensions: Vec<u64>,
    pub kind: TensorType,
    pub row_bytes: u64,
    pub bytes: u64,
    shard: usize,
    offset: u64,
}

impl Tensor {
    // Matching an already gathered window needs the offset but does not
    // issue a new request, so it must not charge the row audit.
    fn checked_offset(&self, first_row: u64, bytes: usize) -> io::Result<u64> {
        let bytes = bytes as u64;
        if !bytes.is_multiple_of(self.row_bytes) {
            return Err(invalid("row read needs a whole number of packed rows"));
        }
        let start = first_row
            .checked_mul(self.row_bytes)
            .ok_or_else(|| invalid("GGUF row offset overflow"))?;
        if start.checked_add(bytes).is_none_or(|end| end > self.bytes) {
            return Err(invalid("row read extends past tensor"));
        }
        Ok(self.offset + start)
    }
}

pub struct Gguf {
    pub metadata: BTreeMap<String, Value>,
    pub tensors: BTreeMap<String, Tensor>,
    files: Vec<std::sync::Arc<File>>,
}

#[cfg(all(feature = "packed-gguf", any(feature = "hip", feature = "cuda")))]
pub(crate) struct RowRead {
    pub(crate) shard: usize,
    pub(crate) offset: u64,
    pub(crate) bytes: usize,
}

struct Header {
    metadata: BTreeMap<String, Value>,
    tensors: BTreeMap<String, Tensor>,
    file: File,
}

fn word<const N: usize>(reader: &mut impl Read) -> io::Result<[u8; N]> {
    let mut bytes = [0; N];
    reader.read_exact(&mut bytes)?;
    Ok(bytes)
}

fn u32_le(reader: &mut impl Read) -> io::Result<u32> {
    Ok(u32::from_le_bytes(word(reader)?))
}
fn u64_le(reader: &mut impl Read) -> io::Result<u64> {
    Ok(u64::from_le_bytes(word(reader)?))
}

fn length(reader: &mut impl Read, maximum: usize) -> io::Result<usize> {
    let count = u64_le(reader)?;
    if count > maximum as u64 {
        return Err(invalid("GGUF count exceeds reader limit"));
    }
    Ok(count as usize)
}

fn string(reader: &mut impl Read) -> io::Result<Vec<u8>> {
    let mut bytes = vec![0; length(reader, 16 * 1024 * 1024)?];
    reader.read_exact(&mut bytes)?;
    Ok(bytes)
}

fn name(reader: &mut impl Read) -> io::Result<String> {
    String::from_utf8(string(reader)?).map_err(|_| invalid("GGUF name is not UTF-8"))
}

fn value(reader: &mut impl Read, kind: u32) -> io::Result<Value> {
    Ok(match kind {
        0 => Value::Unsigned(u8::from_le_bytes(word(reader)?) as u64),
        1 => Value::Signed(i8::from_le_bytes(word(reader)?) as i64),
        2 => Value::Unsigned(u16::from_le_bytes(word(reader)?) as u64),
        3 => Value::Signed(i16::from_le_bytes(word(reader)?) as i64),
        4 => Value::Unsigned(u32_le(reader)? as u64),
        5 => Value::Signed(i32::from_le_bytes(word(reader)?) as i64),
        6 => Value::Float(f32::from_le_bytes(word(reader)?) as f64),
        7 => match u8::from_le_bytes(word(reader)?) {
            0 => Value::Bool(false),
            1 => Value::Bool(true),
            _ => return Err(invalid("invalid GGUF boolean")),
        },
        8 => Value::String(string(reader)?),
        9 => {
            let element = u32_le(reader)?;
            if element == 9 {
                return Err(invalid("nested GGUF arrays are unsupported"));
            }
            let count = length(reader, 4 * 1024 * 1024)?;
            Value::Array(
                (0..count)
                    .map(|_| value(reader, element))
                    .collect::<io::Result<_>>()?,
            )
        }
        10 => Value::Unsigned(u64_le(reader)?),
        11 => Value::Signed(i64::from_le_bytes(word(reader)?)),
        12 => Value::Float(f64::from_le_bytes(word(reader)?)),
        _ => return Err(invalid(format!("unknown GGUF metadata type {kind}"))),
    })
}

impl Header {
    fn read(path: &Path, shard: usize) -> io::Result<Self> {
        let file = File::open(path)?;
        let size = file.metadata()?.len();
        let mut reader = BufReader::new(file);
        if word::<4>(&mut reader)? != *b"GGUF" || u32_le(&mut reader)? != 3 {
            return Err(invalid("expected little-endian GGUF v3"));
        }
        let tensor_count = length(&mut reader, 1_000_000)?;
        let metadata_count = length(&mut reader, 100_000)?;
        let mut metadata = BTreeMap::new();
        for _ in 0..metadata_count {
            let key = name(&mut reader)?;
            let kind = u32_le(&mut reader)?;
            if metadata.insert(key, value(&mut reader, kind)?).is_some() {
                return Err(invalid("duplicate GGUF metadata key"));
            }
        }
        let alignment = match metadata.get("general.alignment") {
            Some(value) => value
                .as_u64()
                .ok_or_else(|| invalid("invalid GGUF alignment"))?,
            None => 32,
        };
        if !alignment.is_power_of_two() {
            return Err(invalid("invalid GGUF alignment"));
        }

        let mut tensors = BTreeMap::new();
        for _ in 0..tensor_count {
            let name = name(&mut reader)?;
            let rank = u32_le(&mut reader)?;
            if !(1..=4).contains(&rank) {
                return Err(invalid(format!("{name}: invalid tensor rank {rank}")));
            }
            let dimensions = (0..rank)
                .map(|_| u64_le(&mut reader))
                .collect::<io::Result<Vec<_>>>()?;
            let kind = TensorType::from_id(u32_le(&mut reader)?)
                .map_err(|err| invalid(format!("{name}: {err}")))?;
            let offset = u64_le(&mut reader)?;
            let (elements, block_bytes) = kind.block();
            if dimensions.contains(&0) || dimensions[0] % elements != 0 || offset % alignment != 0 {
                return Err(invalid(format!(
                    "{name}: invalid tensor geometry or alignment"
                )));
            }
            let row_bytes = (dimensions[0] / elements)
                .checked_mul(block_bytes)
                .ok_or_else(|| invalid("tensor row size overflow"))?;
            let bytes = dimensions[1..]
                .iter()
                .try_fold(row_bytes, |size, &n| size.checked_mul(n))
                .ok_or_else(|| invalid("tensor size overflow"))?;
            if tensors
                .insert(
                    name,
                    Tensor {
                        #[cfg(all(
                            feature = "model-deepseek41",
                            any(feature = "hip", feature = "cuda")
                        ))]
                        audit: Default::default(),
                        dimensions,
                        kind,
                        row_bytes,
                        bytes,
                        shard,
                        offset,
                    },
                )
                .is_some()
            {
                return Err(invalid("duplicate GGUF tensor name"));
            }
        }
        let data = reader
            .stream_position()?
            .checked_next_multiple_of(alignment)
            .ok_or_else(|| invalid("GGUF data offset overflow"))?;
        for (name, tensor) in &mut tensors {
            tensor.offset = data
                .checked_add(tensor.offset)
                .ok_or_else(|| invalid("GGUF offset overflow"))?;
            if tensor
                .offset
                .checked_add(tensor.bytes)
                .is_none_or(|end| end > size)
            {
                return Err(invalid(format!("{name}: tensor extends past end of shard")));
            }
        }
        Ok(Self {
            metadata,
            tensors,
            file: reader.into_inner(),
        })
    }

    fn number(&self, key: &str) -> io::Result<Option<u64>> {
        self.metadata
            .get(key)
            .map(|v| v.as_u64().ok_or_else(|| invalid(format!("invalid {key}"))))
            .transpose()
    }
}

#[cfg(all(feature = "packed-gguf", any(feature = "hip", feature = "cuda")))]
/// Decode an IEEE binary16 weight without rounding the result.
pub(crate) fn decode_f16(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exponent = u32::from((bits >> 10) & 31);
    let fraction = u32::from(bits & 1023);
    let magnitude = match exponent {
        0 => (fraction as f32 * (1.0 / 16777216.0)).to_bits(),
        31 => 0x7f80_0000 | (fraction << 13),
        _ => ((exponent + 112) << 23) | (fraction << 13),
    };
    f32::from_bits(sign | magnitude)
}

impl Gguf {
    /// For a split checkpoint, pass its first shard; the rest must be in the same directory.
    pub fn open(path: &Path) -> io::Result<Self> {
        let first = Header::read(path, 0)?;
        let count = first.number("split.count")?.unwrap_or(1);
        let total = first.number("split.tensors.count")?;
        if !(1..=99999).contains(&count) || first.number("split.no")?.unwrap_or(0) != 0 {
            return Err(invalid("pass the first shard of the GGUF checkpoint"));
        }
        let mut model = Self {
            metadata: first.metadata,
            tensors: first.tensors,
            files: vec![first.file.into()],
        };
        if count > 1 {
            let suffix = format!("-00001-of-{count:05}.gguf");
            let prefix = path
                .file_name()
                .and_then(|name| name.to_str())
                .and_then(|name| name.strip_suffix(&suffix))
                .ok_or_else(|| invalid("invalid split GGUF filename"))?;
            for shard in 1..count {
                let path =
                    path.with_file_name(format!("{prefix}-{:05}-of-{count:05}.gguf", shard + 1));
                let header = Header::read(&path, shard as usize).map_err(|err| {
                    io::Error::new(err.kind(), format!("{}: {err}", path.display()))
                })?;
                if header.number("split.no")? != Some(shard)
                    || header.number("split.count")? != Some(count)
                    || header.number("split.tensors.count")? != total
                {
                    return Err(invalid(format!(
                        "{}: inconsistent GGUF split metadata",
                        path.display()
                    )));
                }
                for (name, tensor) in header.tensors {
                    if model.tensors.insert(name, tensor).is_some() {
                        return Err(invalid("duplicate tensor across GGUF shards"));
                    }
                }
                model.files.push(header.file.into());
            }
        }
        if total.is_some_and(|total| model.tensors.len() as u64 != total) {
            return Err(invalid("GGUF tensor count disagrees with split metadata"));
        }
        Ok(model)
    }

    #[cfg(feature = "model-deepseek41")]
    /// Attach a single named tensor stored outside the numbered GGUF shards.
    /// The main checkpoint remains the sole source of model metadata.
    pub(crate) fn attach_tensor(&mut self, path: &Path, name: &str) -> io::Result<()> {
        let mut header = Header::read(path, self.files.len())?;
        // An external table can retain the original checkpoint's tensor
        // count, even when its shard number has been reset to zero.
        let count = header.number("split.count")?.unwrap_or(1);
        let index = header.number("split.no")?.unwrap_or(0);
        let total = header.number("split.tensors.count")?;
        let combined = Some(self.tensors.len() as u64 + 1);
        let standalone =
            count == 1 && index == 0 && (matches!(total, None | Some(1)) || total == combined);
        let last = count == self.files.len() as u64 + 1 && index == count - 1 && total == combined;
        if !(standalone || last)
            || header.tensors.len() != 1
            || !header.tensors.contains_key(name)
            || self.tensors.contains_key(name)
        {
            return Err(invalid(format!(
                "expected a standalone {name} absent from the main GGUF"
            )));
        }
        self.tensors.append(&mut header.tensors);
        self.files.push(header.file.into());
        Ok(())
    }

    pub fn shard_count(&self) -> usize {
        self.files.len()
    }

    pub fn tensor(&self, name: &str) -> io::Result<&Tensor> {
        self.tensors
            .get(name)
            .ok_or_else(|| invalid(format!("missing GGUF tensor {name}")))
    }

    /// Reads complete packed rows into a caller-owned buffer.
    pub fn read_rows(&self, name: &str, first_row: u64, output: &mut [u8]) -> io::Result<()> {
        let (shard, offset) = self.row_location(name, first_row, output.len())?;
        self.files[shard].read_exact_at(output, offset)
    }

    #[cfg(all(feature = "packed-gguf", any(feature = "hip", feature = "cuda")))]
    pub(crate) fn gather_rows(
        &self,
        name: &str,
        indices: &[u64],
        output: &mut [u8],
        pool: Option<&rayon::ThreadPool>,
    ) -> io::Result<()> {
        use rayon::prelude::*;
        let stride = usize::try_from(self.tensor(name)?.row_bytes).map_err(io::Error::other)?;
        if stride == 0 || stride.checked_mul(indices.len()) != Some(output.len()) {
            return Err(invalid("invalid gathered row buffer size"));
        }
        let read = |(bytes, &row): (&mut [u8], &u64)| self.read_rows(name, row, bytes);
        if let Some(pool) = pool {
            pool.install(|| {
                output
                    .par_chunks_exact_mut(stride)
                    .zip(indices)
                    .try_for_each(read)
            })
        } else {
            output
                .chunks_exact_mut(stride)
                .zip(indices)
                .try_for_each(read)
        }
    }

    #[cfg(all(feature = "packed-gguf", any(feature = "hip", feature = "cuda")))]
    pub(crate) fn read_rows_parallel(
        &self,
        name: &str,
        first_row: u64,
        output: &mut [u8],
        pool: &rayon::ThreadPool,
    ) -> io::Result<()> {
        use rayon::prelude::*;

        let (shard, offset) = self.row_location(name, first_row, output.len())?;
        let file = &self.files[shard];
        if output.is_empty() {
            return Ok(());
        }
        let part_bytes = output.len().div_ceil(pool.current_num_threads());
        pool.install(|| {
            output
                .par_chunks_mut(part_bytes)
                .enumerate()
                .try_for_each(|(index, part)| {
                    file.read_exact_at(part, offset + (index * part_bytes) as u64)
                })
        })
    }

    #[cfg(all(feature = "packed-gguf", any(feature = "hip", feature = "cuda")))]
    pub(crate) fn row_read(&self, name: &str, first_row: u64, bytes: usize) -> io::Result<RowRead> {
        let (shard, offset) = self.row_location(name, first_row, bytes)?;
        Ok(RowRead {
            shard,
            offset,
            bytes,
        })
    }

    #[cfg(all(feature = "packed-gguf", any(feature = "hip", feature = "cuda")))]
    pub(crate) fn clone_shards(&self) -> io::Result<Vec<File>> {
        self.files.iter().map(|file| file.try_clone()).collect()
    }

    /// Hint only on this model's open file descriptions, including their
    /// duplicates used by gather. This does not discard cached pages.
    #[cfg(all(feature = "model-deepseek41", feature = "cuda"))]
    pub(crate) fn advise_random_reads(&self) {
        use std::os::fd::AsRawFd;
        for file in &self.files {
            // SAFETY: the descriptor stays live and length zero covers the
            // entire shard. Unsupported hints do not affect correctness.
            let _ = unsafe { libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_RANDOM) };
        }
    }

    #[cfg(all(feature = "model-deepseek41", any(feature = "hip", feature = "cuda")))]
    pub(crate) fn audit_rows(
        &self,
        selected: impl Fn(&str) -> bool,
        sealed: bool,
    ) -> io::Result<std::sync::Arc<RowAudit>> {
        let audit = std::sync::Arc::new(RowAudit {
            sealed,
            ..Default::default()
        });
        let mut count = 0;
        for (name, tensor) in &self.tensors {
            if selected(name) {
                tensor
                    .audit
                    .set(audit.clone())
                    .map_err(|_| invalid("tensor already monitored"))?;
                count += 1;
            }
        }
        if count == 0 {
            return Err(invalid("no tensors selected for row audit"));
        }
        Ok(audit)
    }

    fn row_location(&self, name: &str, first_row: u64, bytes: usize) -> io::Result<(usize, u64)> {
        let tensor = self.tensor(name)?;
        let offset = tensor.checked_offset(first_row, bytes)?;
        #[cfg(all(feature = "model-deepseek41", any(feature = "hip", feature = "cuda")))]
        if let Some(audit) = tensor.audit.get() {
            if audit.sealed {
                return Err(invalid("attempt to read a preloaded tensor from disk"));
            }
            audit
                .bytes
                .fetch_add(bytes as u64, std::sync::atomic::Ordering::Relaxed);
        }
        Ok((tensor.shard, offset))
    }
}

#[cfg(all(test, feature = "model-deepseek41", feature = "server"))]
#[test]
fn external_tensor_checks_shard_index_and_preserves_main_metadata() -> io::Result<()> {
    use std::io::Write;
    let write = |name: &str,
                 part: u32,
                 parts: u32,
                 total: u32,
                 byte: u8|
     -> io::Result<tempfile::NamedTempFile> {
        let mut file = tempfile::NamedTempFile::new()?;
        let mut header = Vec::from(*b"GGUF");
        header.extend(3u32.to_le_bytes());
        header.extend(1u64.to_le_bytes());
        header.extend(3u64.to_le_bytes());
        for (key, n) in [
            ("split.no", part),
            ("split.count", parts),
            ("split.tensors.count", total),
        ] {
            header.extend((key.len() as u64).to_le_bytes());
            header.extend(key.as_bytes());
            header.extend(4u32.to_le_bytes());
            header.extend(n.to_le_bytes());
        }
        header.extend((name.len() as u64).to_le_bytes());
        header.extend(name.as_bytes());
        header.extend(1u32.to_le_bytes());
        header.extend(32u64.to_le_bytes());
        header.extend(20u32.to_le_bytes());
        header.extend(0u64.to_le_bytes());
        header.resize(header.len().next_multiple_of(32), 0);
        file.write_all(&header)?;
        file.write_all(&[byte; 18])?;
        Ok(file)
    };
    let main = write("base", 0, 1, 1, 9)?;
    for (part, parts, total) in [(1, 2, 2), (0, 1, 1), (0, 1, 2)] {
        let mut model = Gguf::open(main.path())?;
        let ple = write("ple", part, parts, total, 13)?;
        assert!(
            model
                .attach_tensor(write("ple", 0, 2, 2, 0)?.path(), "ple")
                .is_err()
        );
        assert!(
            model
                .attach_tensor(write("ple", 1, 2, 3, 0)?.path(), "ple")
                .is_err()
        );
        assert!(
            model
                .attach_tensor(write("ple", 0, 1, 3, 0)?.path(), "ple")
                .is_err()
        );
        assert!(model.attach_tensor(ple.path(), "wrong").is_err());
        assert_eq!(model.shard_count(), 1);
        model.attach_tensor(ple.path(), "ple")?;
        #[cfg(all(feature = "model-deepseek41", feature = "cuda"))]
        model.advise_random_reads();
        assert_eq!(model.shard_count(), 2);
        assert!(model.attach_tensor(ple.path(), "ple").is_err());
        assert_eq!(model.metadata["split.count"].as_u64(), Some(1));
        let mut row = [0; 18];
        model.read_rows("ple", 0, &mut row)?;
        assert_eq!(row, [13; 18]);
        model.read_rows("base", 0, &mut row)?;
        assert_eq!(row, [9; 18]);

        #[cfg(all(feature = "model-deepseek41", any(feature = "hip", feature = "cuda")))]
        {
            let tracked = model.audit_rows(|name| name == "ple", false)?;
            let sealed = model.audit_rows(|name| name == "base", true)?;
            model.read_rows("ple", 0, &mut row)?;
            assert_eq!(tracked.take_bytes(), 18);
            assert_eq!(tracked.take_bytes(), 0);
            assert!(model.read_rows("base", 0, &mut row).is_err());
            assert!(model.row_read("base", 0, 18).is_err());
            assert_eq!(sealed.take_bytes(), 0);
            assert!(model.audit_rows(|_| false, true).is_err());
            assert!(model.audit_rows(|n| n == "base", false).is_err());
        }
    }
    Ok(())
}
