//! Single-sequence NC text path. The device buffers outlive the immutable launch plan.
#[cfg(any(feature = "nc-server", feature = "nc-hip-server"))]
mod http;
#[cfg(any(feature = "nc-server", feature = "nc-hip-server"))]
mod vision;
// One projected row per merged 28x28 patch. GB10 can reserve the full
// image budget up front without displacing the HIP expert cache.
const IMAGE_ROWS: usize = if cfg!(feature = "nc-hip-server") {
    8192
} else {
    48_400
};
mod mtp;
use super::super::{edit::Edit, tekken::Tekken};
use super::{Buffer, MATRIX, Ptr, Result, Shard, ok};
use std::{io::Write, os::unix::fs::FileExt, path::Path, ptr::null_mut};

#[repr(C)]
#[derive(Default)]
struct Connection {
    read: Ptr,
    scale: Ptr,
    keep: Ptr,
    write: Ptr,
}
#[repr(C)]
#[derive(Default)]
struct Mixer {
    residual: Connection,
    q: Ptr,
    k: Ptr,
    v: Ptr,
    o: Ptr,
    cq: Ptr,
    ck: Ptr,
    cv: Ptr,
    gate: Ptr,
    beta: Ptr,
    decay: Ptr,
    a: Ptr,
    bias: Ptr,
    norm: Ptr,
    iq: Ptr,
    ik: Ptr,
    iw: Ptr,
    iqw: Ptr,
    iqb: Ptr,
    ikw: Ptr,
    ikb: Ptr,
    keys: Ptr,
    low: [Ptr; 6],
    #[cfg(feature = "nc-hip-server")]
    gram: Ptr,
    #[cfg(feature = "nc-hip-server")]
    gram_o: Ptr,

    #[cfg(feature = "nc-hip-server")]
    q8: u32,
    #[cfg(feature = "nc-hip-server")]
    embed8: u32,
}
#[repr(C)]
#[derive(Default)]
struct Feed {
    residual: Connection,
    input: Ptr,
    output: Ptr,
    shortcut: Ptr,
    scale: Ptr,
    router: Ptr,
    bias: Ptr,
    down: Ptr,
    norm: Ptr,
    up: Ptr,
    first: Ptr,
    second: Ptr,
    compact_in: u32,
    compact_out: u32,
    offsets: Ptr,
    low_in: Ptr,
    low_out: Ptr,
    #[cfg(feature = "nc-hip-server")]
    histogram: Ptr,
    #[cfg(feature = "nc-hip-server")]
    residency: Ptr,
    #[cfg(feature = "nc-hip-server")]
    swap_period: u32,
    #[cfg(feature = "nc-hip-server")]
    projection8: u32,
    #[cfg(feature = "nc-hip-server")]
    router8: u32,
    #[cfg(feature = "nc-hip-server")]
    gram_in: Ptr,
    #[cfg(feature = "nc-hip-server")]
    gram_out: Ptr,
    #[cfg(feature = "nc-hip-server")]
    gram_skip: Ptr,
    #[cfg(feature = "nc-hip-server")]
    gram_up: Ptr,
}
#[repr(C)]
#[derive(Default)]
struct Adjustment {
    basis: Ptr,
    strength: Ptr,
}
unsafe extern "C" {
    fn nc_begin_graph() -> i32;
    fn nc_end_graph(graph: *mut Ptr) -> i32;
    fn nc_replay(graph: Ptr, work: Ptr, pos: u32, width: u32) -> i32;
    fn nc_destroy_graph(graph: Ptr);

    fn nc_prompt_stage(
        m: *const Mixer,
        f: *const Feed,
        e: &Adjustment,
        s: Ptr,
        r: Ptr,
        state: Ptr,
        pos: u32,
        width: u32,
    ) -> i32;
    fn nc_check_scales(bank: Ptr, flag: Ptr, host: *mut u32) -> i32;
    fn nc_transpose_down(bank: Ptr, dst: Ptr, compact: u32) -> i32;
    fn nc_shrink_scales(bank: Ptr, dst: Ptr) -> i32;
    fn nc_center_columns(data: Ptr, offsets: Ptr, width: u32) -> i32;
    fn nc_compact(src: Ptr, dst: Ptr, count: i32) -> i32;
    fn nc_pack_bf16(p: Ptr, count: i32, words: *mut u32) -> i32;
    fn nc_temp_bytes() -> usize;
    fn nc_history_bytes() -> usize;
    #[cfg_attr(feature = "nc-hip-server", link_name = "nc_set")]
    fn cudaMemset(p: Ptr, v: i32, n: usize) -> i32;
    #[cfg_attr(feature = "nc-hip-server", link_name = "nc_mem_info")]
    fn cudaMemGetInfo(free: *mut usize, total: *mut usize) -> i32;
    fn nc_clear_branch(s: Ptr) -> i32;
    fn nc_start(table: Ptr, token: Ptr, streams: Ptr, width: u32, embed8: u32, images: Ptr) -> i32;
    fn nc_shortcut(f: &Feed, s: Ptr, streams: Ptr) -> i32;
    fn nc_encode11(src: Ptr, dst: Ptr, tiles: i32, result: *mut u32) -> i32;
    fn nc_mixer(m: &Mixer, e: &Adjustment, s: Ptr, streams: Ptr, state: Ptr, pos: u32) -> i32;
    fn nc_feed(f: &Feed, e: &Adjustment, s: Ptr, streams: Ptr) -> i32;
    fn nc_pack8(raw: Ptr, dst: Ptr, tiles: i32) -> i32;
    #[cfg(feature = "nc-hip-server")]
    fn nc_feedback8(raw: Ptr, dst: Ptr, tiles: i32, width: i32, feedback: Ptr) -> i32;
    #[cfg(feature = "nc-hip-server")]
    fn nc_fixed_round(raw: Ptr, dst: Ptr, tiles: i32, feedback: Ptr) -> i32;
    fn nc_four(raw: Ptr, dst: Ptr, tiles: i32) -> i32;
    fn nc_two(raw: Ptr, dst: Ptr) -> i32;
    fn nc_finish(
        read: Ptr,
        norm: Ptr,
        head: Ptr,
        head_q8: u32,
        screen: Ptr,
        s: Ptr,
        streams: Ptr,
        token: Ptr,
    ) -> i32;
}
struct Stage {
    mixer: Option<Mixer>,
    feed: Option<Feed>,
    adjust: Adjustment,
    state: Ptr,
}
struct Model {
    lookup: usize,
    context: usize,
    depth: usize,
    mtp: Option<mtp::Mtp>,
    embedding: Ptr,
    images: Ptr,
    embed8: u32,
    stages: Vec<Stage>,
    read: Ptr,
    norm: Ptr,
    head: Ptr,
    head_q8: u32,
    screen: Ptr,
    _buffers: Vec<Buffer>,
}

// Bind the same typed plan twice. First validate every extent and compute
// the allocation size, then upload directly into its final device layout.
enum DecodeCopy {
    Head,
    Q4,
    Q8,
}
// Reserve both MTP banks first: each speculative step revisits them.
// W1 reads every input weight; W2 skips inactive pairs after activation.
#[cfg(feature = "nc-hip-server")]
#[derive(Default)]
struct BankBudget {
    remaining: usize,
    draft: usize,
    hot: Option<Vec<[[bool; 512]; 2]>>,
    swap_period: u32,
}
#[cfg(feature = "nc-hip-server")]
impl BankBudget {
    fn new(bytes: usize, mtp: bool) -> Self {
        Self {
            remaining: bytes,
            hot: None,
            swap_period: 0,
            draft: if mtp { bytes.min(2 * 512 * MATRIX) } else { 0 },
        }
    }
    // Scores are per-domain normalized counts in routed layer order.
    fn rank(&mut self, rows: Vec<Vec<u32>>, down: u32) -> Result<()> {
        if rows.len() != PATTERN.iter().filter(|&&op| op == b'E').count()
            || rows
                .iter()
                .any(|r| r.len() != 512 || r.iter().all(|&x| x == 0))
            || down > 100
        {
            return Err("invalid NC expert profile or W2 cost".into());
        }
        let mut order = Vec::new();
        for ((i, _), row) in PATTERN
            .iter()
            .enumerate()
            .filter(|&(_, op)| *op == b'E')
            .zip(rows)
        {
            for (id, n) in row.into_iter().enumerate() {
                for (side, weight) in [100, down].into_iter().enumerate() {
                    order.push((
                        std::cmp::Reverse(u64::from(n) * u64::from(weight)),
                        i - 1,
                        side,
                        id,
                    ));
                }
            }
        }
        order.sort_unstable();
        let mut hot = vec![[[false; 512]; 2]; PATTERN.len()];
        for (_, layer, side, id) in order
            .into_iter()
            .take((self.remaining - self.draft) / MATRIX)
        {
            hot[layer][side][id] = true;
        }
        self.hot = Some(hot);
        Ok(())
    }
    fn take(&mut self, bytes: usize, draft: bool, first: bool) -> bool {
        let room = if draft {
            self.remaining
        } else {
            self.remaining.saturating_sub(self.draft)
        };
        if (!draft && !first) || bytes > room {
            return false;
        }
        self.remaining -= bytes;
        true
    }
}

#[derive(Default)]
enum FixedQ4 {
    #[default]
    Off,
    #[cfg(feature = "nc-hip-server")]
    Fit,
    #[cfg(feature = "nc-hip-server")]
    Nearest,
    #[cfg(feature = "nc-hip-server")]
    Ldlq(Option<std::path::PathBuf>),
}

impl FixedQ4 {
    fn enabled(&self) -> bool {
        !matches!(self, Self::Off)
    }

    #[cfg(feature = "nc-hip-server")]
    fn bundled_feedback(index: usize) -> Result<Vec<u8>> {
        // Only the strict upper triangle of each 64-channel block is nonzero.
        const LEN: usize = 48 * 64 * 63 / 2 * 4;
        const DATA: &[u8; 32 * LEN] = include_bytes!("../nano-ldlq.bin");
        if PATTERN.get(index) != Some(&b'M') {
            return Err("invalid GDP layer".into());
        }
        let layer = PATTERN[..index].iter().filter(|&&op| op == b'M').count();
        let mut src = &DATA[layer * LEN..(layer + 1) * LEN];
        let mut data = vec![0; 3072 * 64 * 4];
        for (i, row) in data.chunks_exact_mut(256).enumerate() {
            let dst = &mut row[(i % 64 + 1) * 4..];
            let (values, rest) = src.split_at(dst.len());
            dst.copy_from_slice(values);
            src = rest;
        }
        Ok(data)
    }

    #[cfg(feature = "nc-hip-server")]
    fn feedback(&self, key: &str) -> Result<Option<Buffer>> {
        let Self::Ldlq(dir) = self else {
            return Ok(None);
        };
        let index = key
            .split('.')
            .nth(1)
            .ok_or("missing GDP index")?
            .parse::<usize>()?;
        let data = match dir {
            Some(dir) => std::fs::read(dir.join(format!("{index}.bin")))?,
            None => Self::bundled_feedback(index)?,
        };
        if data.len() != 3072 * 64 * 4
            || !data
                .as_chunks::<4>()
                .0
                .iter()
                .all(|&v| f32::from_le_bytes(v).is_finite())
        {
            return Err("invalid LDLQ feedback".into());
        }
        Ok(Some(Buffer::upload(&data)?))
    }
}

#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
struct ExtraQ8 {
    shared: bool,
    dense: bool,
    embedding: bool,
    attention: bool,
    moe: bool,
    router: bool,
}
impl ExtraQ8 {
    fn resolve(spec: Option<&str>, fixed: bool) -> Result<Self> {
        Self::parse(spec.unwrap_or(if fixed { "shared,dense" } else { "0" }))
    }

    fn cuda(spec: Option<&str>, low_bit: bool) -> Result<Self> {
        let groups = Self::resolve(spec, low_bit)?;
        if groups.moe || groups.router || groups.embedding || groups.attention {
            return Err("CUDA supports only shared and dense for HAYASE_NC_EXTRA_Q8".into());
        }
        Ok(groups)
    }

    fn parse(spec: &str) -> Result<Self> {
        let mut options = Self::default();
        if spec == "0" {
            return Ok(options);
        }
        if spec == "all" {
            return Self::parse("shared,dense,embedding,attention,moe,router");
        }
        for group in spec.split(',') {
            match group {
                "shared" => options.shared = true,
                "dense" => options.dense = true,
                "embedding" => options.embedding = true,
                "attention" => options.attention = true,
                "moe" => options.moe = true,
                "router" => options.router = true,

                _ => return Err(format!("invalid HAYASE_NC_EXTRA_Q8 group {group}").into()),
            }
        }
        Ok(options)
    }
}

struct Loader {
    #[cfg(feature = "nc-hip-server")]
    q8_dir: Option<std::path::PathBuf>,
    extra: ExtraQ8,
    #[cfg(feature = "nc-hip-server")]
    budget: BankBudget,
    head_q8: bool,
    fixed_q4: FixedQ4,
    low_bit: bool,
    context: usize,
    depth: usize,
    shards: Vec<Shard>,
    buffers: Vec<Buffer>,
    upload: bool,
    bytes: usize,
}
impl Loader {
    fn open(dir: &Path) -> Result<Self> {
        let low_bit = std::env::var_os("HAYASE_NC_LOW_BIT_DECODE")
            .map_or(!cfg!(feature = "nc-hip-server"), |v| v == "1");
        #[cfg(feature = "nc-hip-server")]
        let fixed_q4 = match std::env::var("HAYASE_NC_FIXED_Q4").as_deref() {
            Err(std::env::VarError::NotPresent) if !low_bit => FixedQ4::Ldlq(None),
            Err(std::env::VarError::NotPresent) | Ok("0") => FixedQ4::Off,
            Ok("1") => FixedQ4::Fit,
            Ok("rtn") => FixedQ4::Nearest,
            Ok("ldlq") => FixedQ4::Ldlq(std::env::var_os("NC_GRAM_DIR").map(Into::into)),
            _ => return Err("HAYASE_NC_FIXED_Q4 must be 0, 1, rtn or ldlq".into()),
        };
        #[cfg(not(feature = "nc-hip-server"))]
        let fixed_q4 = FixedQ4::Off;
        let head_q8 = cfg!(feature = "nc-hip-server")
            && match std::env::var("HAYASE_NC_HEAD_Q8").as_deref() {
                Err(std::env::VarError::NotPresent) => !low_bit,
                Ok("0") => false,
                Ok("1") => true,
                _ => return Err("HAYASE_NC_HEAD_Q8 must be 0 or 1".into()),
            };
        let spec = std::env::var("HAYASE_NC_EXTRA_Q8").ok();
        let extra = if cfg!(feature = "nc-hip-server") {
            let groups =
                ExtraQ8::resolve(spec.as_deref(), !low_bit && (fixed_q4.enabled() || head_q8))?;
            if (fixed_q4.enabled() || head_q8 || groups != ExtraQ8::default()) && low_bit {
                return Err("select fixed quantization or low-bit decode, not both".into());
            }
            groups
        } else {
            ExtraQ8::cuda(spec.as_deref(), low_bit)?
        };
        let shards = (1..=4)
            .map(|i| Shard::open(&dir.join(format!("consolidated-{i:05}-of-00004.safetensors"))))
            .collect::<Result<_>>()?;
        Ok(Self {
            #[cfg(feature = "nc-hip-server")]
            budget: BankBudget::default(),
            #[cfg(feature = "nc-hip-server")]
            q8_dir: std::env::var_os("NC_Q8_GRAM_DIR").map(Into::into),
            head_q8,
            extra,
            fixed_q4,
            low_bit,
            shards,
            buffers: vec![],
            bytes: 0,
            context: 2048,
            depth: 0,
            upload: false,
        })
    }

    fn alloc(&mut self, n: usize) -> Result<Ptr> {
        self.bytes += n;
        if !self.upload {
            return Ok(null_mut());
        }
        let b = Buffer::new(n)?;
        let p = b.0;
        self.buffers.push(b);
        Ok(p)
    }
    fn copy(&self, key: &str, kind: &str, shape: &[usize], dst: Ptr, offset: usize) -> Result<()> {
        let (file, t) = self
            .shards
            .iter()
            .find_map(|s| s.tensors.get(key).map(|t| (s, t)))
            .ok_or_else(|| format!("missing {key}"))?;
        let size = shape.iter().product::<usize>()
            * match kind {
                "BF16" => 2,
                "F32" => 4,
                "U8" => 1,
                _ => unreachable!(),
            };
        let [a, b] = t.data_offsets;
        if t.dtype != kind
            || t.shape != shape
            || b.checked_sub(a) != Some(size as u64)
            || file
                .start
                .checked_add(b)
                .is_none_or(|end| end > file.file.metadata().map_or(0, |m| m.len()))
        {
            return Err(format!("invalid NC tensor {key}").into());
        }
        if self.upload {
            let buffer = self
                .buffers
                .last()
                .filter(|v| v.0 == dst)
                .ok_or("invalid upload target")?;
            let mut chunk = vec![0u8; size.min(16 << 20)];
            for at in (0..size).step_by(chunk.len()) {
                let n = chunk.len().min(size - at);
                file.file
                    .read_exact_at(&mut chunk[..n], file.start + a + at as u64)?;
                buffer.put(offset + at, &chunk[..n])?;
            }
        }
        Ok(())
    }
    fn bf(&mut self, key: &str, shape: &[usize]) -> Result<Ptr> {
        let dst = self.alloc(2 * shape.iter().product::<usize>())?;
        self.copy(key, "BF16", shape, dst, 0)?;
        Ok(dst)
    }
    fn q8(&mut self, key: &str, shape: &[usize]) -> Result<Ptr> {
        let n = shape.iter().product::<usize>();
        if n % 256 != 0 {
            return Err("invalid Q8 size".into());
        }
        let tiles = n / 256;
        let dst = self.alloc(tiles * 66 * 4)?;
        if self.upload {
            self.bf(key, shape)?;
            let raw = self.buffers.pop().ok_or("missing BF16 matrix")?;
            self.bytes -= raw.1;
            #[cfg(feature = "nc-hip-server")]
            if let Some(dir) = &self.q8_dir
                && key != "tok_embeddings.weight"
            {
                let data = std::fs::read(dir.join(format!("{key}.bin")))?;
                if data.len() != shape[1] * 64 * 4
                    || shape[1] % 128 != 0
                    || !data
                        .chunks_exact(4)
                        .all(|x| f32::from_le_bytes(x.try_into().unwrap()).is_finite())
                {
                    return Err(format!("invalid Q8 feedback for {key}").into());
                }
                let feedback = Buffer::upload(&data)?;
                ok(unsafe {
                    nc_feedback8(
                        raw.0,
                        dst,
                        (tiles * 2).try_into()?,
                        shape[1].try_into()?,
                        feedback.0,
                    )
                })?;
                return Ok(dst);
            }
            ok(unsafe { nc_pack8(raw.0, dst, (tiles * 2).try_into()?) })?;
        } else {
            self.copy(key, "BF16", shape, null_mut(), 0)?;
        }
        Ok(dst)
    }
    fn projection(&mut self, key: &str, shape: &[usize], q8: bool) -> Result<Ptr> {
        if q8 {
            self.q8(key, shape)
        } else {
            self.packed(key, shape)
        }
    }
    fn packed(&mut self, key: &str, shape: &[usize]) -> Result<Ptr> {
        let count = shape.iter().product::<usize>();
        let size = 2 * count + 4 * (count / 256 + 1);
        let dst = self.alloc(size)?;
        self.copy(key, "BF16", shape, dst, 0)?;
        if !self.upload {
            return Ok(dst);
        }
        let staging = self.buffers.pop().unwrap();
        self.bytes -= size;
        let result = Self::compact(&staging, count)?;
        self.bytes += result.1;
        let ptr = result.0;
        self.buffers.push(result);
        Ok(ptr)
    }
    fn compact(staging: &Buffer, count: usize) -> Result<Buffer> {
        let n = count.try_into()?;
        let mut words = 0;
        ok(unsafe { nc_pack_bf16(staging.0, n, &mut words) })?;
        let result = Buffer::new(words as usize * 4)?;
        ok(unsafe { nc_compact(staging.0, result.0, n) })?;
        Ok(result)
    }
    // Keep the temporary checkpoint layout on device. Only final expert
    // banks consume mapped RAM on the discrete GPU.
    #[cfg(feature = "nc-hip-server")]
    fn addresses(&mut self, n: usize, layer: &str, first: bool) -> Result<Vec<usize>> {
        let draft = layer == "mtp_layers.0";
        let mask = if let Some(hot) = &self.budget.hot
            && !draft
        {
            let i = layer
                .strip_prefix("layers.")
                .ok_or("unknown NC layer")?
                .parse::<usize>()?;
            hot[i][usize::from(!first)]
        } else {
            [self.budget.take(n, draft, first); 512]
        };
        let mut addresses = vec![0; 512];
        let stride = n / 512;
        for device in [true, false] {
            let bytes = mask.iter().filter(|&&v| v == device).count() * stride;
            if bytes == 0 {
                continue;
            }
            let b = if device {
                Buffer::new(bytes)?
            } else {
                Buffer::bank(bytes)?
            };
            let mut next = b.0 as usize;
            for (addr, &v) in addresses.iter_mut().zip(&mask) {
                if v == device {
                    *addr = next;
                    next += stride;
                }
            }
            self.bytes += bytes;
            self.buffers.push(b);
        }
        Ok(addresses)
    }
    #[cfg(feature = "nc-hip-server")]
    fn pointer_table(&mut self, addresses: Vec<usize>) -> Result<Ptr> {
        let b = Buffer::upload(
            &addresses
                .into_iter()
                .flat_map(usize::to_ne_bytes)
                .collect::<Vec<_>>(),
        )?;
        self.bytes += b.1;
        let ptr = b.0;
        self.buffers.push(b);
        Ok(ptr)
    }
    fn final_bank(&mut self, n: usize, _layer: &str, _first: bool) -> Result<Ptr> {
        #[cfg(feature = "nc-hip-server")]
        if self.upload {
            let addresses = self.addresses(n, _layer, _first)?;
            return self.pointer_table(addresses);
        }
        self.alloc(n)
    }
    fn bank(&mut self, p: &str, name: &str, rows: usize, cols: usize) -> Result<(Ptr, u32)> {
        let dst = self.alloc(512 * MATRIX)?;
        for id in 0..512 {
            let key = format!("{p}.experts.{id}.{name}.weight");
            self.copy(&key, "U8", &[rows, cols / 2], dst, id * MATRIX)?;
            self.copy(
                &format!("{key}_scale"),
                "U8",
                &[rows, cols / 32],
                dst,
                id * MATRIX + rows * cols / 2,
            )?;
        }
        if self.upload {
            let flag = Buffer::new(4)?;
            let mut invalid = 0;
            ok(unsafe { nc_check_scales(dst, flag.0, &mut invalid) })?;
            if cols == 4096 {
                let raw = self.buffers.pop().unwrap();
                self.bytes -= raw.1;
                let compact = u32::from(invalid == 0);
                let transposed = self.final_bank(
                    if compact == 1 {
                        512 * 4096 * 396
                    } else {
                        raw.1
                    },
                    p,
                    false,
                )?;
                ok(unsafe { nc_transpose_down(raw.0, transposed, compact) })?;
                return Ok((transposed, compact));
            }
            ok(unsafe { super::nc_interleave(dst) })?;
            if invalid == 0 {
                let raw = self.buffers.pop().unwrap();
                self.bytes -= raw.1;
                let packed = self.final_bank(512 * 4096 * 396, p, true)?;
                ok(unsafe { nc_shrink_scales(raw.0, packed) })?;
                return Ok((packed, 1));
            }
            #[cfg(feature = "nc-hip-server")]
            {
                let raw = self.buffers.pop().unwrap();
                self.bytes -= raw.1;
                let addresses = self.addresses(raw.1, p, true)?;
                for (i, &dst) in addresses.iter().enumerate() {
                    ok(unsafe {
                        super::cudaMemcpy(dst as Ptr, raw.0.byte_add(i * MATRIX), MATRIX, 4)
                    })?;
                }
                return Ok((self.pointer_table(addresses)?, 0));
            }
        }
        Ok((dst, 0))
    }
    fn connection(&mut self, p: &str) -> Result<Connection> {
        if p.starts_with("mtp_layers.") {
            return Ok(Connection {
                scale: self.bf(&format!("{p}_norm.weight"), &[3072])?,
                ..Default::default()
            });
        }
        Ok(Connection {
            read: self.bf(&format!("{p}_connection.reader.read_logit"), &[3])?,
            scale: self.bf(&format!("{p}_norm.weight"), &[3072])?,
            keep: self.bf(
                &format!("{p}_connection.writer.discount.retention_logit"),
                &[3],
            )?,
            write: self.bf(&format!("{p}_connection.writer.write_logit"), &[3])?,
        })
    }
    fn packed11(&mut self, key: &str, rows: usize, low: &mut Ptr) -> Result<Ptr> {
        self.packed11_matrix(key, [rows, 3072], null_mut(), DecodeCopy::Q4, low)
    }
    fn packed11_matrix(
        &mut self,
        key: &str,
        shape: [usize; 2],
        offsets: Ptr,
        kind: DecodeCopy,
        low: &mut Ptr,
    ) -> Result<Ptr> {
        if !offsets.is_null() && !matches!(shape, [3072, 4096 | 12288]) {
            return Err("unexpected W2 size".into());
        }
        if shape[1] % 1024 != 0 {
            return Err("unsupported 11-bit matrix width".into());
        }
        let tiles = shape[0] * shape[1] / 256;
        if self.head_q8 && matches!(kind, DecodeCopy::Head) {
            return self.q8(key, &shape);
        }
        // Replace the recurrent Q/K/V/Z matrices for every batch width.
        // The two small control projections retain the original encoding.
        let replace = self.fixed_q4.enabled()
            && matches!(kind, DecodeCopy::Q4)
            && key.contains(".attention.")
            && shape[0] >= 1536;
        // Only the legacy low-bit decode path also retains the original matrix.
        // Include the decode copy in both the dry plan and the real upload.
        if self.low_bit || replace {
            let words = match kind {
                DecodeCopy::Head => 20,
                DecodeCopy::Q4 => 36,
                DecodeCopy::Q8 => 66,
            };
            *low = self.alloc(tiles * words * 4)?;
        }
        // 88 words of payload, two of metadata, at most 40 for exceptions.
        // The tail starts after two counters padded to a 32-byte boundary.
        let worst = (tiles * 130 + 8) * 4;

        if !self.upload {
            self.copy(key, "BF16", &shape, null_mut(), 0)?;
            if replace {
                return Ok(null_mut());
            }
            return self.alloc(worst);
        }
        self.bf(key, &shape)?;
        let raw = self.buffers.pop().ok_or("missing BF16 input buffer")?;
        self.bytes -= raw.1;
        #[cfg(feature = "nc-hip-server")]
        if replace && !matches!(self.fixed_q4, FixedQ4::Fit) {
            let feedback = self.fixed_q4.feedback(key)?;
            ok(unsafe {
                nc_fixed_round(
                    raw.0,
                    *low,
                    tiles.try_into()?,
                    feedback.as_ref().map_or(null_mut(), |b| b.0),
                )
            })?;
            return Ok(null_mut());
        }
        if self.low_bit || replace {
            ok(unsafe {
                match kind {
                    DecodeCopy::Head => nc_two(raw.0, *low),
                    DecodeCopy::Q4 => nc_four(raw.0, *low, tiles.try_into()?),
                    DecodeCopy::Q8 => nc_pack8(raw.0, *low, (tiles * 2).try_into()?),
                }
            })?;
        }
        if replace {
            return Ok(null_mut());
        }
        if !offsets.is_null() {
            ok(unsafe { nc_center_columns(raw.0, offsets, shape[1] as u32) })?;
        }
        let staging = Buffer::new(worst)?;
        let mut result = [0u32; 2];
        ok(unsafe { nc_encode11(raw.0, staging.0, tiles.try_into()?, result.as_mut_ptr()) })?;
        if result[1] != 0 || result[0] as usize > tiles * 40 {
            return Err(format!("invalid 11-bit packing for {key}").into());
        }
        drop(raw);
        let size = (tiles * 90 + 8 + result[0] as usize) * 4;
        let dst = self.alloc(size)?;
        ok(unsafe { super::cudaMemcpy(dst, staging.0, size, 3) })?;
        Ok(dst)
    }
    fn mixer(&mut self, p: &str, gdp: bool) -> Result<Mixer> {
        let q8 = self.extra.attention && p.starts_with("layers.");
        let p = format!("{p}.attention");
        let mut low = [null_mut(); 6];
        let mut input = |i: usize, name: &str, recurrent_rows, attention_rows| {
            let key = format!("{p}.{name}.weight");
            if gdp {
                self.packed11(&key, recurrent_rows, &mut low[i])
            } else {
                self.projection(&key, &[attention_rows, 3072], q8)
            }
        };
        let q = input(0, "wq", 3072, 4096)?;
        let k = input(1, "wk", 9216, 256)?;
        let v = input(2, "wv", 4608, 256)?;
        let mut m = Mixer {
            residual: self.connection(&p)?,
            low,
            q,
            k,
            v,
            #[cfg(feature = "nc-hip-server")]
            q8: u32::from(q8),
            #[cfg(feature = "nc-hip-server")]
            embed8: u32::from(self.extra.embedding),
            o: self.projection(
                &format!("{p}.wo.weight"),
                &[3072, if gdp { 1536 } else { 4096 }],
                q8,
            )?,
            ..Mixer::default()
        };
        if gdp {
            m.cq = self.bf(&format!("{p}.q_conv1d.weight"), &[3072, 4])?;
            m.ck = self.bf(&format!("{p}.k_conv1d.weight"), &[9216, 4])?;
            m.cv = self.bf(&format!("{p}.v_conv1d.weight"), &[4608, 4])?;
            m.gate = self.packed11(&format!("{p}.wo_gate.weight"), 1536, &mut m.low[3])?;
            m.beta = self.packed11(&format!("{p}.w_beta.weight"), 72, &mut m.low[4])?;
            m.decay = self.packed11(&format!("{p}.w_decay.weight"), 24, &mut m.low[5])?;
            m.a = self.bf(&format!("{p}.decay.A_log"), &[24])?;
            m.bias = self.bf(&format!("{p}.decay.dt_bias"), &[24])?;
            m.norm = self.bf(&format!("{p}.o_norm.weight"), &[1536])?;
        } else if self.context > 2048 {
            let idx = format!("{p}.indexer");
            m.iq = self.packed(&format!("{idx}.wq_b.weight"), &[512, 3072])?;
            m.ik = self.packed(&format!("{idx}.wk.weight"), &[128, 3072])?;
            m.iw = self.packed(&format!("{idx}.weights_proj.weight"), &[4, 3072])?;
            m.iqw = self.bf(&format!("{idx}.q_input_norm.weight"), &[3072])?;
            m.iqb = self.bf(&format!("{idx}.q_input_norm.bias"), &[3072])?;
            m.ikw = self.bf(&format!("{idx}.k_norm.weight"), &[128])?;
            m.ikb = self.bf(&format!("{idx}.k_norm.bias"), &[128])?;
            m.keys = self.alloc(self.context.next_multiple_of(32) * KEY_ROW_BYTES)?;
        }
        Ok(m)
    }
    fn feed(&mut self, p: &str, moe: bool) -> Result<Feed> {
        let (name, width) = if moe {
            ("shared_experts", 4096)
        } else {
            ("ffn.ffn", 12288)
        };
        let main = p.starts_with("layers.");
        let fixed = main
            && if moe {
                self.extra.shared
            } else {
                self.extra.dense
            };
        let offsets = if fixed {
            null_mut()
        } else {
            self.alloc(width)?
        };
        let (mut low_in, mut low_out) = (null_mut(), null_mut());
        let mut f = Feed {
            offsets,
            residual: self.connection(&format!("{p}.ffn"))?,
            input: if fixed {
                low_in = self.q8(&format!("{p}.{name}.w1.weight"), &[width, 3072])?;
                null_mut()
            } else {
                self.packed11_matrix(
                    &format!("{p}.{name}.w1.weight"),
                    [width, 3072],
                    null_mut(),
                    DecodeCopy::Q8,
                    &mut low_in,
                )?
            },
            output: if fixed {
                low_out = self.q8(&format!("{p}.{name}.w2.weight"), &[3072, width])?;
                null_mut()
            } else {
                self.packed11_matrix(
                    &format!("{p}.{name}.w2.weight"),
                    [3072, width],
                    offsets,
                    if moe { DecodeCopy::Q8 } else { DecodeCopy::Q4 },
                    &mut low_out,
                )?
            },
            low_in,
            low_out,
            ..Feed::default()
        };
        if moe {
            if p != "mtp_layers.0" {
                f.shortcut = self.bf(&format!("{p}.shortcut_moe_reader.read_logit"), &[3])?;
            }
            f.scale = self.bf(&format!("{p}.shortcut_moe_pre_norm.weight"), &[3072])?;
            #[cfg(feature = "nc-hip-server")]
            {
                f.projection8 = u32::from(main && self.extra.moe);
                f.router8 = u32::from(main && self.extra.router);
            }
            f.router = self.projection(
                &format!("{p}.gate.weight"),
                &[512, 3072],
                main && self.extra.router,
            )?;
            f.bias = self.alloc(512 * 4)?;
            self.copy(&format!("{p}.router_biases"), "F32", &[512], f.bias, 0)?;
            f.down = self.projection(
                &format!("{p}.routed_expert_down_proj.weight"),
                &[768, 3072],
                main && self.extra.moe,
            )?;
            f.norm = self.bf(&format!("{p}.routed_expert_norm.weight"), &[768])?;
            f.up = self.projection(
                &format!("{p}.routed_expert_up_proj.weight"),
                &[3072, 768],
                main && self.extra.moe,
            )?;
            (f.first, f.compact_in) = self.bank(p, "w1", 4096, 768)?;
            (f.second, f.compact_out) = self.bank(p, "w2", 768, 4096)?;
            #[cfg(feature = "nc-hip-server")]
            if self.upload
                && self.budget.swap_period > 0
                && f.compact_in == 1
                && let Some(layer) = p.strip_prefix("layers.")
                && let Some(hot) = &self.budget.hot
            {
                let mask = &hot[layer.parse::<usize>()?][0];
                if mask.contains(&true) && mask.contains(&false) {
                    // Device flags, decaying counts, clock and two expert IDs.
                    let mut state = vec![0u32; 512 * 2 + 3];
                    for (v, &flag) in state.iter_mut().zip(mask) {
                        *v = u32::from(flag);
                    }
                    let buf = Buffer::upload(
                        &state
                            .into_iter()
                            .flat_map(u32::to_ne_bytes)
                            .collect::<Vec<_>>(),
                    )?;
                    self.bytes += buf.1;
                    f.residency = buf.0;
                    f.swap_period = self.budget.swap_period;
                    self.buffers.push(buf);
                }
            }
        }
        Ok(f)
    }
    fn floats(&mut self, v: &[f32]) -> Result<Ptr> {
        let p = self.alloc(4 * v.len())?;
        if self.upload {
            self.buffers.last().unwrap().put(
                0,
                &v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>(),
            )?;
        }
        Ok(p)
    }
    fn bind(&mut self, edits: Option<&[Edit]>) -> Result<Model> {
        let lookup = mtp::lookup_limit(self.depth, std::env::var("HAYASE_NC_LOOKUP").as_deref());
        let checkpoints = self.depth.max(lookup);
        let embedding = self.projection(
            "tok_embeddings.weight",
            &[262144, 3072],
            self.extra.embedding,
        )?;
        let mut stages = Vec::new();
        for (i, &op) in PATTERN.iter().enumerate() {
            if op == b'E' {
                continue;
            }
            let p = format!("layers.{i}");
            let mut stage = Stage {
                mixer: None,
                feed: None,
                adjust: Adjustment::default(),
                state: null_mut(),
            };
            if let Some(e) = edit_index(i).and_then(|j| edits?.get(j)) {
                stage.adjust = Adjustment {
                    basis: self.floats(&e.basis)?,
                    strength: self.floats(&e.strength)?,
                };
            }
            if op != b'-' {
                stage.mixer = Some(self.mixer(&p, op == b'M')?);
                let n = if op == b'M' {
                    unsafe { nc_history_bytes() * (1 + checkpoints) }
                } else {
                    self.context * 512 * 4
                };
                stage.state = self.alloc(n)?;
                if self.upload {
                    ok(unsafe { cudaMemset(stage.state, 0, n) })?;
                }
            }
            let moe = PATTERN.get(i + 1) == Some(&b'E');
            if moe || op == b'-' {
                stage.feed = Some(self.feed(&p, moe)?);
            }
            stages.push(stage);
        }
        let mut screen = null_mut();
        Ok(Model {
            lookup,
            context: self.context,
            depth: self.depth,
            mtp: self.bind_mtp()?,
            embedding,
            images: if cfg!(any(feature = "nc-server", feature = "nc-hip-server"))
                && self.context == SERVER_CONTEXT
                && self
                    .shards
                    .iter()
                    .any(|s| s.tensors.contains_key("vision_encoder.patch_conv.weight"))
            {
                self.alloc(IMAGE_ROWS * 3072 * 4)?
            } else {
                null_mut()
            },
            embed8: u32::from(self.extra.embedding),
            stages,
            read: self.bf("wide_residual_readout.read_logit", &[3])?,
            norm: self.bf("norm.weight", &[3072])?,
            head_q8: u32::from(self.head_q8),
            head: self.packed11_matrix(
                "output.weight",
                [262144, 3072],
                null_mut(),
                DecodeCopy::Head,
                &mut screen,
            )?,
            screen,
            _buffers: std::mem::take(&mut self.buffers),
        })
    }
}
const KEY_ROW_BYTES: usize = 129 * 4;
const SERVER_CONTEXT: usize = 262144;
const PATTERN: &[u8] = b"M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";

// Blocks are numbered by mixer, not the sublayer IDs in Safetensors.
// A standalone dense FFN belongs to the preceding mixer.
fn edit_index(layer: usize) -> Option<usize> {
    let count = PATTERN[..=layer]
        .iter()
        .filter(|&&op| matches!(op, b'M' | b'*'))
        .count();
    count.checked_sub(9).filter(|&index| index < 28)
}
struct Graph(Ptr);
impl Graph {
    fn capture(enqueue: impl FnOnce() -> Result<()>) -> Result<Self> {
        let mut exec = null_mut();
        ok(unsafe { nc_begin_graph() })?;
        let captured = enqueue();
        // End even an invalidated capture, so future calls can use the stream.
        let status = unsafe {
            nc_end_graph(if captured.is_ok() {
                &mut exec
            } else {
                null_mut()
            })
        };
        captured?;
        ok(status)?;
        Ok(Self(exec))
    }
    fn replay(&self, work: &Buffer, pos: u32, width: u32) -> Result<()> {
        ok(unsafe { nc_replay(self.0, work.0, pos, width) })
    }
}
impl Drop for Graph {
    fn drop(&mut self) {
        unsafe { nc_destroy_graph(self.0) }
    }
}
struct Session {
    // Drop graphs before freeing any allocation they reference.
    batch_graphs: [Option<Graph>; mtp::MAX_LOOKUP],
    graphs: Option<[Option<Graph>; 2]>,
    model: Model,
    #[cfg(any(feature = "nc-server", feature = "nc-hip-server"))]
    vision_shards: Vec<Shard>,
    #[cfg(any(feature = "nc-server", feature = "nc-hip-server"))]
    projected: vision::Projected,
    image_rows: Vec<u32>,
    scratch: Buffer,
    streams: Buffer,
    token: Buffer,
    accepted: usize,
    proposed: usize,
    #[cfg(test)]
    decode_calls: usize,
    #[cfg(test)]
    verified_batches: usize,
    #[cfg(test)]
    branches: usize,
    #[cfg(test)]
    attention_rows: [usize; 2],
    pos: u32,
}
// MTP and the recurrent state consume only real tokens. The CUDA projection
// kernels still need a full final tile, including space for its KV writes.
fn projection_rows(width: usize) -> usize {
    if cfg!(feature = "cuda") && width >= 96 {
        width.next_multiple_of(256)
    } else {
        width
    }
}

fn prompt_chunk(tokens: usize, capacity: usize, remaining: usize) -> usize {
    let n = tokens.min(capacity);
    let rows = projection_rows(n);
    if n % 256 >= 96 && rows > n && rows <= capacity.min(remaining) {
        n
    } else if n >= 256 {
        n / 256 * 256
    } else if n >= 32 {
        32
    } else if n >= 16 {
        16
    } else {
        4
    }
}

// Reuse staging headroom only after the model has its original expert budget.
fn prefill_width(free: usize, row: usize, context: usize) -> (usize, usize) {
    // The router, feed and mixer reuse a tile of 256 full rows. Only
    // routed expert fields scale with the prompt (see expert_offset).
    let budget = free.saturating_sub(2usize << 30);
    for (pages, limit) in [(3072, 16384), (2048, 8192)] {
        if pages == 3072 && context < 16384 {
            continue;
        }
        let width = limit.min(context / 256 * 256);
        if pages * row + (9216 * 4 + 4) * width <= budget {
            return (pages, width);
        }
    }
    (2048, 2048)
}
impl Session {
    fn new(mut l: Loader, edits: Option<&[Edit]>) -> Result<Self> {
        let (mut free, mut total) = (0, 0);
        ok(unsafe { cudaMemGetInfo(&mut free, &mut total) })?;
        // GB10 shares physical RAM. Reclaimable file pages are absent from CUDA free bytes.
        #[cfg(not(feature = "nc-hip-server"))]
        let available = total.min(crate::memory::host_available());
        #[cfg(feature = "nc-hip-server")]
        let available = {
            // The dry plan includes two full-size expert matrices per MoE layer.
            // Reserve host headroom before pinning and leave VRAM for staging,
            // scratch, and the output head. Account for the optional MTP layer.
            let layers =
                PATTERN.iter().filter(|&&op| op == b'E').count() + usize::from(l.depth > 0);
            let banks = layers * 2 * 512 * MATRIX;
            if crate::memory::host_available() < banks + (16usize << 30) {
                return Err("not enough available RAM for mapped NC experts".into());
            }
            free + banks
        };
        let row = unsafe { nc_temp_bytes() };
        let max_width = match std::env::var("HAYASE_NC_PREFILL_CHUNK").as_deref() {
            Err(std::env::VarError::NotPresent) => {
                if cfg!(feature = "nc-hip-server") {
                    2048
                } else {
                    16384
                }
            }
            #[cfg(not(feature = "nc-hip-server"))]
            Ok("8192") => 8192,
            #[cfg(not(feature = "nc-hip-server"))]
            Ok("16384") => 16384,
            Ok(s) if matches!(s, "256" | "512" | "1024" | "2048" | "4096") => s.parse::<usize>()?,
            _ => return Err("unsupported HAYASE_NC_PREFILL_CHUNK for this backend".into()),
        };

        let width = [4096, 2048, 1024, 512, 256, 32]
            .into_iter()
            .find(|&width| {
                width <= max_width
                    && width <= l.context
                    && l.bytes + (row + 9216 * 4 + 4) * width + (4usize << 30) <= available
            })
            .ok_or("not enough free GPU memory for NC")?;
        #[cfg(feature = "nc-hip-server")]
        {
            let limit = std::env::var("HAYASE_NC_EXPERT_VRAM_MIB")
                .ok()
                .map(|s| s.parse::<usize>())
                .transpose()?
                .unwrap_or(usize::MAX)
                .saturating_mul(1 << 20);
            let spare = available - l.bytes - (row + 9216 * 4 + 4) * width - (4usize << 30);
            l.budget = BankBudget::new(limit.min(spare), l.depth > 0);
            #[cfg(test)]
            eprintln!(
                "NC main matrix slots {}",
                (l.budget.remaining - l.budget.draft) / MATRIX
            );
            let path = std::env::var_os("HAYASE_NC_EXPERT_PROFILE")
                .unwrap_or_else(|| "builtin:nc-nano".into());
            if path != "none" {
                let rows = if path == "builtin:nc-nano" {
                    serde_json::from_slice(include_bytes!("../nano-profile.json"))?
                } else if path == "builtin:nc-nano-decode" {
                    serde_json::from_slice(include_bytes!("../nano-decode-profile.json"))?
                } else {
                    serde_json::from_slice(&std::fs::read(path)?)?
                };
                let down = std::env::var("HAYASE_NC_W2_COST")
                    .ok()
                    .map(|s| s.parse())
                    .transpose()?
                    .unwrap_or(0);
                l.budget.rank(rows, down)?;
                l.budget.swap_period = std::env::var("HAYASE_NC_SWAP_PERIOD")
                    .ok()
                    .map(|s| s.parse())
                    .transpose()?
                    .unwrap_or(2);
            }
        }
        l.upload = true;
        l.bytes = 0;
        let model = l.bind(edits)?;
        #[cfg(feature = "nc-hip-server")]
        let (pages, width) = if width == 2048
            && std::env::var_os("HAYASE_NC_PREFILL_CHUNK").is_none()
            && l.extra.shared
            && l.extra.dense
            && l.fixed_q4.enabled()
            && l.head_q8
        {
            ok(unsafe { cudaMemGetInfo(&mut free, &mut total) })?;
            prefill_width(free, row, l.context)
        } else {
            (width, width)
        };
        #[cfg(not(feature = "nc-hip-server"))]
        let (pages, width) = if width >= 2048 {
            // Leave the same 4 GiB shared-memory reserve used in the dry plan.
            // prefill_width already sets aside 2 GiB for the GPU.
            prefill_width(
                available.saturating_sub(l.bytes + (2usize << 30)),
                row,
                l.context.min(max_width),
            )
        } else {
            (width, width)
        };
        let scratch = row * pages;
        #[cfg(test)]
        eprintln!(
            "NC allocated {} scratch {} width {}",
            l.bytes, scratch, width
        );
        Ok(Self {
            graphs: None,
            batch_graphs: std::array::from_fn(|_| None),
            model,
            #[cfg(any(feature = "nc-server", feature = "nc-hip-server"))]
            vision_shards: l.shards,
            #[cfg(any(feature = "nc-server", feature = "nc-hip-server"))]
            projected: Default::default(),
            image_rows: Vec::new(),
            scratch: Buffer::new(scratch)?,
            streams: Buffer::new(3072 * 3 * 4 * width)?,
            token: Buffer::new(4 * width)?,
            accepted: 0,
            proposed: 0,
            #[cfg(test)]
            decode_calls: 0,
            #[cfg(test)]
            verified_batches: 0,
            #[cfg(test)]
            branches: 0,
            #[cfg(test)]
            attention_rows: [0; 2],
            pos: 0,
        })
    }
    // Keep the real vocabulary IDs in the sampler, history and MTP ring.
    fn staged_id(&self, i: usize, id: u32) -> u32 {
        if id == 10 {
            self.image_rows
                .get(self.pos as usize + i)
                .copied()
                .unwrap_or(id)
        } else {
            id
        }
    }
    fn prompt_batch(&mut self, ids: &[u32], cancelled: &dyn Fn() -> bool) -> Result<()> {
        let width = ids.len();
        let rows = projection_rows(width);
        if !(matches!(width, 4 | 16 | 32)
            || ((256..=16384).contains(&rows) && rows.is_multiple_of(256))
            || (width >= 2 && width <= self.model.depth + 1))
            || rows > self.token.1 / 4
            || self.pos as usize + rows > self.model.context
            || ids.iter().any(|&v| v >= 262144)
        {
            return Err("invalid NC prompt batch".into());
        }
        let mut bytes = Vec::with_capacity(rows * 4);
        bytes.extend(
            ids.iter()
                .enumerate()
                .flat_map(|(i, &id)| self.staged_id(i, id).to_le_bytes()),
        );
        bytes.resize(rows * 4, 0);
        self.token.put(0, &bytes)?;
        self.run_batch(width, false, cancelled)
    }
    fn run_batch(
        &mut self,
        width: usize,
        drafted: bool,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<()> {
        if width < 2
            || width > self.token.1 / 4
            || self.pos as usize + width > self.model.context
            || (width <= 3 && width > self.model.depth + 1)
            || (drafted
                && width > 3
                && !(self.model.lookup >= width - 1 && matches!(width, 5 | 9 | 13)))
        {
            return Err("invalid NC verification width or position".into());
        }
        if width == 3 && !drafted {
            ok(unsafe { nc_clear_branch(self.scratch.0) })?;
        }
        if (drafted || width <= 3) && self.graphs.is_some() {
            let index = width - 2;
            if self.batch_graphs[index].is_none() {
                self.batch_graphs[index] = Some(Graph::capture(|| {
                    self.enqueue_batch(width, u32::MAX, cancelled)
                })?);
            }
            self.batch_graphs[index].as_ref().unwrap().replay(
                &self.scratch,
                self.pos,
                width as u32,
            )?;
        } else {
            self.enqueue_batch(width, self.pos, cancelled)?;
        }
        if !drafted && let Some(m) = &self.model.mtp {
            let mut j = 0;
            while j < width {
                if j + 32 <= width && self.pos + j as u32 > 0 {
                    ok(unsafe {
                        mtp::nc_mtp_prompt32(
                            m,
                            self.model.embedding,
                            self.token.0.byte_add(j * 4),
                            // MTP tiles run sequentially and share scratch.
                            self.scratch.0,
                            self.pos + j as u32,
                            self.model.read,
                            self.model.norm,
                            self.streams.0.byte_add(j * 9216 * 4),
                            self.model.images,
                        )
                    })?;
                    j += 32;
                } else {
                    self.prime(j)?;
                    self.remember(j)?;
                    j += 1;
                }
            }
        }
        self.pos += width as u32;
        Ok(())
    }
    fn enqueue_batch(&self, width: usize, pos: u32, cancelled: &dyn Fn() -> bool) -> Result<()> {
        unsafe {
            ok(nc_start(
                self.model.embedding,
                self.token.0,
                self.streams.0,
                projection_rows(width) as u32,
                self.model.embed8,
                self.model.images,
            ))?;
            for stage in &self.model.stages {
                // A wide tile lasts several seconds. Stop queuing layers on disconnect.
                if projection_rows(width) >= 256 && cancelled() {
                    return Err("cancelled".into());
                }
                ok(nc_prompt_stage(
                    stage
                        .mixer
                        .as_ref()
                        .map_or(std::ptr::null(), std::ptr::from_ref),
                    stage
                        .feed
                        .as_ref()
                        .map_or(std::ptr::null(), std::ptr::from_ref),
                    &stage.adjust,
                    self.scratch.0,
                    self.streams.0,
                    stage.state,
                    pos,
                    width as u32,
                ))?;
            }
        }
        Ok(())
    }
    fn prompt(&mut self, ids: &[u32]) -> Result<()> {
        self.prompt_until(ids, true, || false)
    }
    fn prompt_until(
        &mut self,
        mut ids: &[u32],
        predict: bool,
        cancelled: impl Fn() -> bool,
    ) -> Result<()> {
        while ids.len() >= 4 {
            let width = prompt_chunk(
                ids.len(),
                self.token.1 / 4,
                self.model.context.saturating_sub(self.pos as usize),
            );
            if cancelled() {
                return Err("cancelled".into());
            }
            self.prompt_batch(&ids[..width], &cancelled)?;
            ids = &ids[width..];
            if predict && ids.is_empty() {
                // The batch already updated the recurrent and MTP state. Project
                // the last residual directly instead of splitting off a token.
                let m = &self.model;
                return ok(unsafe {
                    nc_finish(
                        m.read,
                        m.norm,
                        m.head,
                        m.head_q8,
                        null_mut(),
                        self.scratch.0,
                        self.streams.0.byte_add((width - 1) * 9216 * 4),
                        self.token.0,
                    )
                });
            }
        }
        for (i, id) in ids.iter().enumerate() {
            self.step(Some(*id), predict && i + 1 == ids.len())?;
        }
        Ok(())
    }
    fn step(&mut self, token: Option<u32>, predict: bool) -> Result<()> {
        if self.pos as usize >= self.model.context {
            return Err("NC context exhausted".into());
        }
        if let Some(id) = token {
            if id >= 262144 {
                return Err("invalid token".into());
            }
            self.token.put(0, &self.staged_id(0, id).to_le_bytes())?;
        }
        self.prime(0)?;
        let index = usize::from(predict);
        match &self.graphs {
            Some(graphs) => match &graphs[index] {
                Some(exec) => exec.replay(&self.scratch, self.pos, 1)?,
                None => {
                    let exec = Graph::capture(|| self.enqueue(predict, u32::MAX))?;
                    exec.replay(&self.scratch, self.pos, 1)?;
                    self.graphs.as_mut().unwrap()[index] = Some(exec);
                }
            },
            None => self.enqueue(predict, self.pos)?,
        }
        self.remember(0)?;
        self.pos += 1;
        Ok(())
    }
    fn enqueue(&self, predict: bool, pos: u32) -> Result<()> {
        let m = &self.model;
        let (s, r) = (self.scratch.0, self.streams.0);
        // Descriptors live on the host. All tensor addresses point to retained
        // device allocations; the next input ID stays on the same stream.
        unsafe {
            ok(nc_start(
                m.embedding,
                self.token.0,
                r,
                1,
                m.embed8,
                m.images,
            ))?;
            for stage in &m.stages {
                if let Some(f) = &stage.feed
                    && !f.router.is_null()
                {
                    ok(nc_shortcut(f, s, r))?;
                }
                if let Some(mix) = &stage.mixer {
                    ok(nc_mixer(mix, &stage.adjust, s, r, stage.state, pos))?;
                }
                if let Some(f) = &stage.feed {
                    ok(nc_feed(f, &stage.adjust, s, r))?;
                }
            }
            if predict {
                ok(nc_finish(
                    m.read,
                    m.norm,
                    m.head,
                    m.head_q8,
                    m.screen,
                    s,
                    r,
                    self.token.0,
                ))?;
            }
        }
        Ok(())
    }
}
fn decode_options(listen: bool, depth: Option<usize>, graph: Option<bool>) -> (usize, bool) {
    (
        depth.unwrap_or(if listen { 2 } else { 0 }),
        graph.unwrap_or(listen),
    )
}

#[test]
fn server_decode_defaults() {
    assert_eq!(decode_options(true, None, None), (2, true));
    assert_eq!(decode_options(false, None, None), (0, false));
    assert_eq!(decode_options(true, Some(0), Some(false)), (0, false));
    assert_eq!(decode_options(true, Some(1), None), (1, true));
}

pub(in crate::models) fn run(
    args: &mut impl Iterator<Item = std::ffi::OsString>,
    out: &mut impl Write,
) -> Result<()> {
    let dir = args
        .next()
        .ok_or("--nc MODEL_DIR --inspect | --prompt TEXT | --chat TEXT [--reasoning-effort low|high|max] [--max-tokens N] [--mtp 0|1|2] [--uncensor FILE]")?;
    let dir = Path::new(&dir);
    let mut depth = None;
    #[cfg(any(feature = "nc-server", feature = "nc-hip-server"))]
    let mut listen = false;
    let mut inspect = false;
    let mut graph = None;
    let mut stats = false;
    let mut prompt = None;
    let mut chat = false;
    let mut effort = None;
    let mut count = 32usize;
    let mut edits = None;
    while let Some(flag) = args.next() {
        match flag.to_str() {
            Some("--mtp") if depth.is_none() => {
                depth = Some(match args.next().as_deref().and_then(|x| x.to_str()) {
                    Some("0") => 0,
                    Some("1") => 1,
                    Some("2") => 2,
                    _ => return Err("expected --mtp 0|1|2".into()),
                })
            }
            #[cfg(any(feature = "nc-server", feature = "nc-hip-server"))]
            Some("--serve") => listen = true,
            Some("--inspect") => inspect = true,
            Some("--graph") => graph = Some(true),
            Some("--no-graph") => graph = Some(false),
            Some("--stats") => stats = true,
            Some("--reasoning-effort") if effort.is_none() => {
                effort = Some(
                    args.next()
                        .ok_or("missing reasoning effort")?
                        .into_string()
                        .map_err(|_| "invalid reasoning effort")?,
                )
            }
            Some("--prompt" | "--chat") if prompt.is_none() => {
                chat = flag == "--chat";
                prompt = Some(
                    args.next()
                        .ok_or("missing prompt")?
                        .into_string()
                        .map_err(|_| "invalid UTF-8")?,
                )
            }
            Some("--max-tokens") => {
                count = args
                    .next()
                    .ok_or("missing token limit")?
                    .to_str()
                    .ok_or("invalid token limit")?
                    .parse()?
            }
            Some("--uncensor") if edits.is_none() => {
                edits = Some(Edit::load(Path::new(
                    &args.next().ok_or("missing NC edit")?,
                ))?)
            }
            _ => return Err("invalid NC argument".into()),
        }
    }
    if !chat && effort.is_some() {
        return Err("--reasoning-effort requires --chat".into());
    }
    #[cfg(not(any(feature = "nc-server", feature = "nc-hip-server")))]
    let listen = false;
    if usize::from(inspect) + usize::from(prompt.is_some()) + usize::from(listen) != 1 {
        return Err("choose one NC mode: --inspect, --prompt, --chat or --serve".into());
    }
    let params: serde_json::Value =
        serde_json::from_reader(std::fs::File::open(dir.join("params.json"))?)?;
    if params["hybrid_layer_pattern"].as_str().map(str::as_bytes) != Some(PATTERN)
        || params["moe"]["num_experts_per_tok"] != 10
        || params["moe"]["routed_scale"] != 3.16
        || params["norm_eps"] != 1e-5
    {
        return Err("unsupported NC architecture".into());
    }
    let mut l = Loader::open(dir)?;
    let (effective_depth, graph) = decode_options(listen, depth, graph);
    l.depth = effective_depth;
    if listen {
        l.context = SERVER_CONTEXT;
    }
    let plan = l.bind(edits.as_deref())?;
    if inspect {
        writeln!(
            out,
            "NC stages={} device_bytes={} context=2048 estimate=before_compaction",
            plan.stages.len(),
            l.bytes
        )?;
        return Ok(());
    }
    drop(plan);
    let t = Tekken::load(&dir.join("tekken.json"))?;
    #[cfg(any(feature = "nc-server", feature = "nc-hip-server"))]
    if listen {
        return http::serve(l, t, edits, graph);
    }
    let text = prompt.unwrap();
    let ids = if chat {
        t.chat(&text, effort.as_deref().unwrap_or("high"))?
    } else {
        let mut ids = vec![1];
        ids.extend(t.encode(&text)?);
        ids
    };
    if count == 0 || count > 2048 || ids.len() + count > 2048 {
        return Err("NC requires 1+ output tokens and at most 2048 total".into());
    }
    let mut session = Session::new(l, edits.as_deref())?;
    if graph {
        session.graphs = Some([None, None]);
    }
    let start = std::time::Instant::now();
    session.prompt(&ids)?;
    let mut first = None;
    let emitted = session.generate(count, |id| {
        match id {
            34 => out.write_all(b"<think>")?,
            35 => out.write_all(b"</think>")?,

            _ => out.write_all(t.token_bytes(id)?)?,
        }
        out.flush()?;
        if stats {
            first.get_or_insert_with(std::time::Instant::now);
        }
        Ok(())
    })?;
    if stats {
        let end = std::time::Instant::now();
        if depth.unwrap_or(0) > 0 {
            eprintln!(
                "MTP accepted={} proposed={}",
                session.accepted, session.proposed
            );
        }
        eprintln!(
            "NC model_bytes={}",
            session.model._buffers.iter().map(|b| b.1).sum::<usize>()
        );
        eprintln!("NC input={} emitted={emitted}", ids.len());
        if let Some(first) = first {
            let elapsed = end - first;
            eprintln!("TTFT {:.3} s", (first - start).as_secs_f64());
            // Match tools/session_bench.py: count all emitted tokens, time from first flush to end.
            if emitted > 1 && !elapsed.is_zero() {
                let rate = emitted as f64 / elapsed.as_secs_f64();
                eprintln!("decode {rate:.2} tok/s decode_ns={}", elapsed.as_nanos());
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    #[ignore = "requires GB10"]
    fn nc_index_roundtrip() -> Result<()> {
        unsafe extern "C" {
            fn nc_key_roundtrip(src: Ptr, keys: Ptr) -> i32;
        }
        // Packed and fallback rows, including NaNs, subnormals and -0.
        let mut words: Vec<u32> = (0u32..128 * 128)
            .map(|i| {
                let x = i.wrapping_mul(2654435761);
                if i / 128 >= 64 {
                    x
                } else {
                    (x & 0x807fffff) | ((115 + (i % 16)) << 23)
                }
            })
            .collect();
        words[96 * 128..96 * 128 + 4].copy_from_slice(&[0, 0x80000000, 1, 0x7fffffff]);
        let src = Buffer::upload(
            &words
                .iter()
                .flat_map(|u| u.to_le_bytes())
                .collect::<Vec<_>>(),
        )?;
        let keys = Buffer::new(128 * KEY_ROW_BYTES)?;
        ok(unsafe { nc_key_roundtrip(src.0, keys.0) })?;
        for j in [31, 63] {
            words.copy_within((j + 1) * 128..(j + 2) * 128, j * 128);
        }
        assert!(src.words()? == words);
        Ok(())
    }
    // Select the instrumented kernels before CUDA graph capture. Read
    // cumulative counts around generation to exclude the prompt itself.
    fn weight_snapshot(trace: bool, enabled: bool) -> Result<u64> {
        unsafe extern "C" {
            fn nc_down_counter(value: *mut u64, enabled: i32) -> i32;
        }
        let mut value = 0;
        if trace {
            ok(unsafe { nc_down_counter(&mut value, i32::from(enabled)) })?;
        }
        Ok(value)
    }

    #[cfg(feature = "nc-hip-server")]
    #[test]
    #[ignore = "requires NC_MODEL and NC_DOMAINS (public calibration data)"]
    fn nc_collect_profile() -> Result<()> {
        let path = std::env::var_os("NC_MODEL").ok_or("NC_MODEL")?;
        let root = Path::new(&path);
        let t = Tekken::load(&root.join("tekken.json"))?;
        let data: std::collections::BTreeMap<String, String> =
            serde_json::from_slice(&std::fs::read(std::env::var("NC_DOMAINS")?)?)?;
        let mut loader = Loader::open(root)?;
        loader.depth = 0;
        loader.context = 8192;
        loader.bind(None)?;
        let mut counters = Vec::new();
        let mut engine = Session::new(loader, None)?;
        for stage in &mut engine.model.stages {
            if let Some(f) = &mut stage.feed
                && !f.first.is_null()
            {
                let buf = Buffer::new(512 * 4)?;
                f.histogram = buf.0;
                counters.push(buf);
            }
        }
        assert_eq!(
            counters.len(),
            PATTERN.iter().filter(|&&op| op == b'E').count()
        );
        let mut out = std::collections::BTreeMap::new();
        for (domain, text) in data {
            let ids = t.encode(&text)?;
            let n = ids.len() / 2048 * 2048;
            assert!(n >= 4096);
            for (part, tokens) in [("train", &ids[..n - 2048]), ("hold", &ids[n - 2048..n])] {
                for b in &counters {
                    ok(unsafe { cudaMemset(b.0, 0, b.1) })?;
                }
                for block in tokens.chunks(8192) {
                    engine.reset_chat()?;
                    engine.prompt_until(block, false, || false)?;
                }
                let mut rows = Vec::new();
                for b in &counters {
                    let row = b.words()?;
                    assert_eq!(row.iter().sum::<u32>() as usize, tokens.len() * 10);
                    rows.push(row);
                }
                eprintln!("profile {domain} {part} {}", tokens.len());
                out.insert(format!("{domain}/{part}"), rows);
            }
        }
        std::fs::write(std::env::var("NC_COUNTS")?, serde_json::to_vec(&out)?)?;
        Ok(())
    }
    #[cfg(feature = "nc-hip-server")]
    #[test]
    #[ignore = "public NC_DOMAINS, no text or token logging"]
    fn nc_decode_profile() -> Result<()> {
        let path = std::env::var_os("NC_MODEL").ok_or("NC_MODEL")?;
        let root = Path::new(&path);
        let t = Tekken::load(&root.join("tekken.json"))?;
        let data: std::collections::BTreeMap<String, String> =
            serde_json::from_slice(&std::fs::read(std::env::var("NC_DOMAINS")?)?)?;
        let mut loader = Loader::open(root)?;
        loader.depth = 2;
        loader.context = SERVER_CONTEXT;
        loader.bind(None)?;
        let mut counters = Vec::new();
        let mut engine = Session::new(loader, None)?;
        engine.graphs = Some([None, None]);
        let collect = std::env::var_os("NC_COUNTS");
        if collect.is_some() {
            for stage in &mut engine.model.stages {
                if let Some(f) = &mut stage.feed
                    && !f.first.is_null()
                {
                    let buf = Buffer::new(512 * 4)?;
                    ok(unsafe { cudaMemset(buf.0, 0, buf.1) })?;
                    f.histogram = buf.0;
                    counters.push(buf);
                }
            }
        }
        let mut out = std::collections::BTreeMap::new();
        for (domain, text) in data {
            let ids = t.encode(&text)?;
            assert!(ids.len() >= 8192);
            for part in ["train", "hold"] {
                if collect.is_none() && part == "train" {
                    continue;
                }
                let mut rows = vec![vec![0u32; 512]; counters.len()];
                for i in 0..if part == "hold" { 1 } else { 4 } {
                    let start = if part == "hold" {
                        ids.len() - 1024
                    } else {
                        i * (ids.len() - 4096) / 4
                    };
                    engine.reset_chat()?;
                    engine.prompt(&ids[start..start + 512])?;
                    engine.token.words()?;
                    for b in &counters {
                        ok(unsafe { cudaMemset(b.0, 0, b.1) })?;
                    }
                    let mut hash = 0u64;
                    let then = std::time::Instant::now();
                    let n = engine.generate_chat(256, false, None, |id| {
                        hash = (hash ^ u64::from(id)).wrapping_mul(0x100000001b3);
                        Ok(())
                    })?;
                    let dt = then.elapsed().as_secs_f64();
                    eprintln!("NCSTAT {domain} {part} {i} {n} {dt:.6} {hash:x}");
                    let mut count = None;
                    for (b, row) in counters.iter().zip(&mut rows) {
                        let vals = b.words()?;
                        let total = vals.iter().sum::<u32>();
                        assert_eq!(*count.get_or_insert(total), total);
                        for (a, v) in row.iter_mut().zip(vals) {
                            *a += v;
                        }
                    }
                }
                if collect.is_some() {
                    out.insert(format!("{domain}/{part}"), rows);
                }
            }
        }
        if let Some(path) = collect {
            std::fs::write(path, serde_json::to_vec(&out)?)?;
        }
        Ok(())
    }
    // Reverse LDL decomposition with 1% diagonal damping. Return only
    // the strict upper triangle; forward rounding adds earlier residuals.
    #[cfg(feature = "nc-hip-server")]
    fn fixed_feedback(block: &[u32]) -> [f32; 4096] {
        assert_eq!(block.len(), 4096);
        let mut h: Vec<f64> = block.iter().map(|&v| f32::from_bits(v) as f64).collect();
        let ridge = (0..64).map(|i| h[i * 65]).sum::<f64>() * 0.01 / 64.;
        if ridge == 0. {
            return [0.; 4096];
        }
        assert!(ridge > 0.);
        let mut u = [0f32; 4096];
        for j in (0..64).rev() {
            let d = h[j * 65] + ridge;
            assert!(d > 0.);
            for i in 0..j {
                let r = h[i * 64 + j] / d;
                u[i * 64 + j] = r as f32;
                for k in i..j {
                    h[i * 64 + k] -= r * h[k * 64 + j];
                }
            }
        }
        u
    }

    #[test]
    fn prompt_tiles_respect_scratch_and_context() {
        let choose = |n| prompt_chunk(n, 4096, 8192);
        assert_eq!(choose(8191), 4096);
        assert_eq!(choose(4096), 4096);
        assert_eq!(choose(257), 256);
        assert_eq!(choose(32), 32);
        assert_eq!(choose(15), 4);
        assert_eq!(prompt_chunk(511, 4096, 511), 256);
        assert_eq!(prompt_chunk(125, 32, 8192), 32);
        if cfg!(feature = "cuda") {
            assert_eq!(choose(4091), 4091);
            assert_eq!(projection_rows(4091), 4096);
            assert_eq!(choose(125), 125);
        } else {
            assert_eq!(choose(4091), 3840);
            assert_eq!(choose(125), 32);
        }
    }

    #[test]
    fn nc_prefill_width() {
        let row = 1465344;
        let reserve = 2usize << 30;
        let small = reserve + row * 2048 + 8192 * (9216 * 4 + 4);
        let large = reserve + row * 3072 + 16384 * (9216 * 4 + 4);
        assert_eq!(prefill_width(small - 1, row, 32768), (2048, 2048));
        assert_eq!(prefill_width(small, row, 32768), (2048, 8192));
        assert_eq!(prefill_width(large - 1, row, 32768), (2048, 8192));
        assert_eq!(prefill_width(large, row, 32768), (3072, 16384));
        assert_eq!(prefill_width(large, row, 9216), (2048, 8192));
        assert_eq!(prefill_width(large, row, 4097), (2048, 4096));
    }
    #[test]
    fn nc_cuda_q8_defaults() {
        let off = ExtraQ8::default();
        assert_eq!(
            ExtraQ8::cuda(None, true).unwrap(),
            ExtraQ8::parse("shared,dense").unwrap()
        );
        assert_eq!(ExtraQ8::cuda(None, false).unwrap(), off);
        assert_eq!(ExtraQ8::cuda(Some("0"), true).unwrap(), off);
        assert!(ExtraQ8::cuda(Some("all"), true).is_err());
    }
    #[test]
    fn nc_extra_q8_groups() {
        assert_eq!(
            ExtraQ8::resolve(None, true).unwrap(),
            ExtraQ8::parse("shared,dense").unwrap()
        );
        assert_eq!(ExtraQ8::resolve(None, false).unwrap(), ExtraQ8::default());
        assert_eq!(
            ExtraQ8::resolve(Some("0"), true).unwrap(),
            ExtraQ8::default()
        );
        assert_eq!(
            ExtraQ8::resolve(Some("all"), false).unwrap(),
            ExtraQ8::parse("all").unwrap()
        );
        assert_eq!(ExtraQ8::parse("0").unwrap(), ExtraQ8::default());
        assert_eq!(
            ExtraQ8::parse("shared,dense").unwrap(),
            ExtraQ8 {
                shared: true,
                dense: true,
                ..Default::default()
            }
        );
        assert_eq!(
            ExtraQ8::parse("all").unwrap(),
            ExtraQ8::parse("embedding,router,attention,moe,dense,shared").unwrap()
        );
        for s in ["", "shared,", "all,invalid", "none", "0,dense"] {
            assert!(ExtraQ8::parse(s).is_err());
        }
    }
    #[cfg(feature = "nc-hip-server")]
    #[test]
    fn nc_bundled_feedback() -> Result<()> {
        assert_eq!(PATTERN.iter().filter(|&&op| op == b'M').count(), 32);
        for (i, &op) in PATTERN.iter().enumerate() {
            if op != b'M' {
                assert!(FixedQ4::bundled_feedback(i).is_err());
                continue;
            }
            let bytes = FixedQ4::bundled_feedback(i)?;
            assert_eq!(bytes.len(), 3072 * 64 * 4);
            assert!(bytes.iter().any(|&b| b != 0));
            for (j, raw) in bytes.as_chunks::<4>().0.iter().enumerate() {
                let v = f32::from_le_bytes(*raw);
                assert!(v.is_finite() && (j / 64 % 64 < j % 64 || v == 0.));
            }
        }
        Ok(())
    }

    #[cfg(feature = "nc-hip-server")]
    #[test]
    fn nc_fixed_feedback() {
        assert_eq!(fixed_feedback(&[0; 4096]), [0.; 4096]);
        let mut h = [0; 4096];
        for i in 0..64 {
            h[i * 65] = 1f32.to_bits();
        }
        assert_eq!(fixed_feedback(&h), [0.; 4096]);
        h[1] = 0.5f32.to_bits();
        h[64] = h[1];
        h[66] = 0.25f32.to_bits();
        h[129] = h[66];
        let u = fixed_feedback(&h);
        let d = 1.01f32;
        assert!((u[66] - 0.25 / d).abs() < 1e-6);
        assert!((u[1] - 0.5 / (d - 0.25 * 0.25 / d)).abs() < 1e-6);
        assert!(
            u.iter()
                .enumerate()
                .all(|(i, &v)| i / 64 < i % 64 || v == 0.)
        );
    }

    #[cfg(feature = "nc-hip-server")]
    #[test]
    #[ignore = "collect block LDLQ statistics from public calibration data on HIP"]
    fn nc_fixed_calibrate() -> Result<()> {
        let root = std::path::PathBuf::from(std::env::var_os("NC_MODEL").ok_or("NC_MODEL")?);
        let q8 = std::env::var_os("NC_Q8_GRAM_DIR");
        let extra = q8.is_some();
        let dir = std::path::PathBuf::from(
            q8.or_else(|| std::env::var_os("NC_GRAM_DIR"))
                .ok_or("NC_GRAM_DIR")?,
        );
        let t = Tekken::load(&root.join("tekken.json"))?;
        let data: std::collections::BTreeMap<String, String> =
            serde_json::from_slice(&std::fs::read(std::env::var("NC_DOMAINS")?)?)?;
        assert!(!data.is_empty());
        let mut l = Loader::open(&root)?;
        assert!(!l.fixed_q4.enabled() && !l.head_q8 && !l.low_bit);
        assert_eq!(l.extra, ExtraQ8::default());
        l.depth = 2;
        l.context = SERVER_CONTEXT;
        l.bind(None)?;
        let mut engine = Session::new(l, None)?;
        let mut grams = Vec::new();
        let mut alloc = |names: Vec<String>, width: usize| -> Result<Ptr> {
            let b = Buffer::new(width * 64 * 4)?;
            ok(unsafe { cudaMemset(b.0, 0, b.1) })?;
            let ptr = b.0;
            grams.push((names, b));
            Ok(ptr)
        };
        for ((i, op), stage) in PATTERN
            .iter()
            .enumerate()
            .filter(|&(_, op)| *op != b'E')
            .zip(&mut engine.model.stages)
        {
            let keys = |names: &[&str]| {
                names
                    .iter()
                    .map(|name| format!("layers.{i}.{name}.weight"))
                    .collect()
            };
            if let Some(m) = &mut stage.mixer {
                if extra {
                    if *op != b'M' {
                        m.gram = alloc(
                            keys(&["attention.wq", "attention.wk", "attention.wv"]),
                            3072,
                        )?;
                    }
                    m.gram_o = alloc(
                        keys(&["attention.wo"]),
                        if *op == b'M' { 1536 } else { 4096 },
                    )?;
                } else if *op == b'M' {
                    m.gram = alloc(vec![i.to_string()], 3072)?;
                }
            }
            if extra && let Some(f) = &mut stage.feed {
                let (name, width) = if !f.router.is_null() {
                    f.gram_skip = alloc(keys(&["gate", "routed_expert_down_proj"]), 3072)?;
                    f.gram_up = alloc(keys(&["routed_expert_up_proj"]), 768)?;
                    ("shared_experts", 4096)
                } else {
                    ("ffn.ffn", 12288)
                };
                f.gram_in = alloc(keys(&[&format!("{name}.w1")]), 3072)?;
                f.gram_out = alloc(keys(&[&format!("{name}.w2")]), width)?;
            }
        }
        let head = if extra {
            alloc(vec!["output.weight".into()], 3072)?
        } else {
            null_mut()
        };
        for text in data.values() {
            let ids = t.encode(text)?;
            engine.reset_chat()?;
            engine.prompt_batch(
                ids.get(..512)
                    .ok_or("calibration input shorter than 512 tokens")?,
                &|| false,
            )?;
            if extra {
                unsafe extern "C" {
                    fn nc_head_gram(read: Ptr, norm: Ptr, streams: Ptr, s: Ptr, gram: Ptr) -> i32;
                }
                for i in [0, 256] {
                    ok(unsafe {
                        nc_head_gram(
                            engine.model.read,
                            engine.model.norm,
                            engine.streams.0.byte_add(i * 9216 * 4),
                            engine.scratch.0,
                            head,
                        )
                    })?;
                }
            }
        }
        std::fs::create_dir(&dir)?;
        for (names, buf) in grams {
            let mut out = Vec::with_capacity(buf.1);
            let words = buf.words()?;
            for block in words.chunks_exact(4096) {
                let u = fixed_feedback(block);
                out.extend(u.into_iter().flat_map(f32::to_le_bytes));
            }
            assert!(words.iter().any(|&w| w != 0), "{names:?}");
            for name in names {
                std::fs::write(dir.join(format!("{name}.bin")), &out)?;
            }
        }
        Ok(())
    }
    #[cfg(any(feature = "nc-server", feature = "nc-hip-server"))]
    fn fixed_quality(engine: &mut Session, t: &Tekken) -> Result<()> {
        use std::io::{Read, Write};
        unsafe extern "C" {
            fn nc_copy_logits(s: Ptr, host: *mut f32) -> i32;
        }
        let Some(path) = std::env::var_os("NC_FIXED_REFERENCE") else {
            return Ok(());
        };
        let save = std::env::var_os("NC_FIXED_SAVE").is_some();
        #[cfg(feature = "nc-hip-server")]
        if save {
            assert!(
                engine.model.head_q8 == 0
                    && engine.model.screen.is_null()
                    && engine
                        .model
                        .stages
                        .iter()
                        .filter_map(|s| s.mixer.as_ref())
                        .all(|m| m.low[0].is_null()),
                "generate reference with unquantized settings"
            );
        }
        let mut file = std::fs::OpenOptions::new()
            .create_new(save)
            .write(save)
            .read(!save)
            .open(path)?;
        if !save {
            assert_eq!(file.metadata()?.len(), 256 * (4 + 262144 * 4));
        }
        let mut bytes = vec![0u8; 262144 * 4];
        let mut logits = vec![0f32; 262144];
        let mut total = 0.;
        let mut matches = 0;
        for (name, input) in [
            (
                "ja",
                "川の水位を毎朝記録し、先週との差を表にまとめます。雨の多い季節には測定場所にも注意してください。この記録をもとに防災計画を立てる方法を説明してください。",
            ),
            (
                "code",
                "Write Python unit tests for this function and explain edge cases.\ndef moving_average(xs, k):\n    return [sum(xs[i:i+k])/k for i in range(len(xs)-k+1)]\n",
            ),
            (
                "math",
                "For every integer n greater than one, consider the sum of the squares of the first n positive integers. Prove the closed form by induction.",
            ),
            (
                "en",
                "A small coastal town operates a railway station and a ferry terminal. The timetable changes each summer. Propose a way to coordinate connections and explain the tradeoffs.",
            ),
        ] {
            // CUDA compares the new prefill with the previous CUDA default.
            // Generate a separate reference with HAYASE_NC_W2_WMMA=0.
            // Exercise full tiles before scoring the same continuation.
            #[cfg(feature = "nc-server")]
            let extended = format!(
                "{}\n{input}",
                (0..1024)
                    .map(|i| format!("Item {i} costs {} credits.\n", i * 17 + 9))
                    .collect::<String>()
            );
            #[cfg(feature = "nc-server")]
            let input = extended.as_str();
            let ids = t.chat(input, "low")?;
            engine.reset_chat()?;
            engine.prompt(&ids)?;
            let mut kl = 0.;
            let mut hits = 0;
            for _ in 0..64 {
                let mut id = [0u8; 4];
                if save {
                    id = engine.token.words()?[0].to_le_bytes();
                    file.write_all(&id)?;
                } else {
                    file.read_exact(&mut id)?;
                }
                engine.step(Some(u32::from_le_bytes(id)), true)?;
                ok(unsafe { nc_copy_logits(engine.scratch.0, logits.as_mut_ptr()) })?;
                assert!(logits.iter().all(|x| x.is_finite()));
                if save {
                    for (p, v) in bytes.chunks_exact_mut(4).zip(&logits) {
                        p.copy_from_slice(&v.to_le_bytes());
                    }
                    file.write_all(&bytes)?;
                    continue;
                }
                file.read_exact(&mut bytes)?;
                let teacher: Vec<_> = bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .copied()
                    .map(f32::from_le_bytes)
                    .collect();
                assert!(teacher.iter().all(|v| v.is_finite()));
                let stats = |x: &[f32]| {
                    let i = (0..x.len()).max_by(|&a, &b| x[a].total_cmp(&x[b])).unwrap();
                    let m = f64::from(x[i]);
                    (
                        i,
                        m + x
                            .iter()
                            .map(|&v| (f64::from(v) - m).exp())
                            .sum::<f64>()
                            .ln(),
                    )
                };
                let (a, z) = stats(&teacher);
                let (b, w) = stats(&logits);
                hits += usize::from(a == b);
                kl += teacher
                    .iter()
                    .zip(&logits)
                    .map(|(&x, &y)| {
                        let logp = f64::from(x) - z;
                        logp.exp() * (logp - f64::from(y) + w)
                    })
                    .sum::<f64>();
            }
            if !save {
                eprintln!("FIXED {name} kl={} top={hits}/64", kl / 64.);
                total += kl;
                matches += hits;
            }
        }
        if !save {
            eprintln!("FIXED all kl={} top={matches}/256", total / 256.);
        }
        Ok(())
    }
    #[test]
    #[ignore = "synthetic long prompt, requires NC_MODEL"]
    fn nc_long_bench() -> Result<()> {
        use std::time::Instant;
        unsafe extern "C" {
            fn nc_copy_logits(s: Ptr, host: *mut f32) -> i32;
        }
        let path = std::env::var_os("NC_MODEL").ok_or("NC_MODEL")?;
        let root = Path::new(&path);
        let mut loader = Loader::open(root)?;
        if std::env::var_os("NC_FIXED_SAVE").is_some() {
            assert_eq!(
                loader.extra,
                ExtraQ8::default(),
                "generate reference without extra Q8"
            );
        }
        loader.depth = 2;
        loader.context = SERVER_CONTEXT;
        loader.bind(None)?;
        let mut engine = Session::new(loader, None)?;
        engine.graphs = Some([None, None]);
        let t = Tekken::load(&root.join("tekken.json"))?;
        let mut ids = t.chat("", "low")?;
        ids.pop();
        let edit = std::env::var_os("NC_BENCH_EDIT").is_some();
        let suffix = if edit {
            let code=(0..32).map(|i|format!("def compute_{i}(value):\n    result = value * {} + {}\n    return result\n\n",17*i+3,13*i+7)).collect::<String>();
            t.encode(&format!("\nReturn the following complete Python code verbatim, changing only the final return value to 42. Start with def.\n{code}\n"))?
        } else {
            t.encode("\nWrite a detailed Python implementation of a database for this inventory, with full unit tests.")?
        };
        let body = t.encode(
            &(0..5000)
                .map(|i| format!("Item {i} costs {} credits.\n", 17 * i + 9))
                .collect::<String>(),
        )?;
        let n = std::env::var("NC_LEN")
            .unwrap_or("34817".into())
            .parse::<usize>()?;
        ids.extend_from_slice(&body[..n - ids.len() - suffix.len() - 1]);
        ids.extend(suffix);
        ids.push(4);
        engine.token.words()?;
        let start = Instant::now();
        engine.prompt(&ids)?;
        engine.token.words()?;
        let ttft = start.elapsed().as_secs_f64();
        let mut logits = vec![0f32; 262144];
        ok(unsafe { nc_copy_logits(engine.scratch.0, logits.as_mut_ptr()) })?;
        assert!(logits.iter().all(|x| x.is_finite()));
        let hash = |h: u64, x: u32| (h ^ u64::from(x)).wrapping_mul(0x100000001b3);
        let bits = logits
            .iter()
            .map(|x| x.to_bits())
            .fold(0xcbf29ce484222325, hash);
        let mut first = None;
        let mut out = 0u64;
        let trace = std::env::var_os("NC_WEIGHT_TRAFFIC").is_some();
        let before = weight_snapshot(trace, true)?;
        let generated = engine.generate_chat(if edit { 512 } else { 128 }, false, None, |id| {
            first.get_or_insert_with(Instant::now);
            out = hash(out, id);
            Ok(())
        })?;
        let dt = first.unwrap().elapsed().as_secs_f64();
        if trace {
            let skipped = weight_snapshot(true, false)? - before;
            engine.report_weight_reads(generated.saturating_sub(1), dt, Some(skipped));
        }
        eprintln!(
            "n={n} ttft={ttft:.3} pp={:.2} logits={bits:x} generated={generated} decode={:.2} hash={out:x} accepted={}/{}",
            n as f64 / ttft,
            generated as f64 / dt,
            engine.accepted,
            engine.proposed
        );
        #[cfg(any(feature = "nc-server", feature = "nc-hip-server"))]
        fixed_quality(&mut engine, &t)?;
        Ok(())
    }
    #[test]
    #[ignore = "requires GB10"]
    fn nc_index_shared_reads() -> Result<()> {
        unsafe extern "C" {
            fn nc_check_rank(
                s: Ptr,
                keys: Ptr,
                q: *const f32,
                count: u32,
                grouped: bool,
                rows: u32,
                fork: bool,
                packed: Ptr,
            ) -> i32;
        }
        let random = |i: u32| (i.wrapping_mul(2654435761) as i32) as f32 / 2147483648.;
        let q: Vec<_> = (0..516 * 16).map(random).collect();
        let keys: Vec<_> = (0..262144 * 128)
            .flat_map(|i| random(i + 111).to_le_bytes())
            .collect();
        let device = Buffer::upload(&keys)?;
        let packed = Buffer::new(262144 * KEY_ROW_BYTES)?;
        for (rows, fork) in [
            (1, false),
            (2, false),
            (3, false),
            (3, true),
            (4, false),
            #[cfg(feature = "cuda")]
            (16, false),
        ] {
            let scratch = Buffer::new(unsafe { nc_temp_bytes() * rows as usize })?;
            for n in [2048 + rows, 8191, 32772, 131071, 262144] {
                let rank = |grouped| -> Result<_> {
                    ok(unsafe { cudaMemset(scratch.0, 0, scratch.1) })?;
                    ok(unsafe {
                        nc_check_rank(
                            scratch.0,
                            device.0,
                            q.as_ptr(),
                            n,
                            grouped,
                            rows,
                            fork,
                            packed.0,
                        )
                    })?;
                    scratch.words()
                };
                assert!(rank(false)? == rank(true)?);
            }
        }
        Ok(())
    }
    #[test]
    #[ignore = "requires GB10 and NC_MODEL"]
    fn nc_long_context() -> Result<()> {
        let path = std::env::var_os("NC_MODEL").ok_or("NC_MODEL")?;
        let mut loader = Loader::open(Path::new(&path))?;
        loader.context = SERVER_CONTEXT;
        loader.depth = 2;
        loader.bind(None)?;
        let mut engine = Session::new(loader, None)?;
        engine.graphs = Some([None, None]);
        let start = std::time::Instant::now();
        for n in 1..=16 {
            let mut ids = vec![1234; 8192];
            if n == 1 {
                ids[0] = 1;
            }
            engine.prompt(&ids)?;
            engine.token.words()?;
            eprintln!(
                "positions={} seconds={:.2}",
                engine.pos,
                start.elapsed().as_secs_f64()
            );
        }
        let mut logits = vec![0f32; 262144];
        unsafe extern "C" {
            fn nc_copy_logits(s: Ptr, host: *mut f32) -> i32;
        }
        ok(unsafe { nc_copy_logits(engine.scratch.0, logits.as_mut_ptr()) })?;
        assert!(logits.iter().all(|x| x.is_finite()));
        assert_eq!(engine.pos, 131072);
        engine.generate_chat(16, false, None, |_| Ok(()))?;
        Ok(())
    }
    use super::*;
    #[test]
    #[ignore = "requires GB10"]
    fn nc_fp4_table() -> Result<()> {
        unsafe extern "C" {
            fn nc_check_fp4_table(result: Ptr) -> i32;
        }
        let result = Buffer::new(32 * 4)?;
        ok(unsafe { nc_check_fp4_table(result.0) })?;
        assert_eq!(result.words()?, [0; 32]);
        #[cfg(feature = "nc-hip-server")]
        {
            let scratch = Buffer::new(unsafe { nc_temp_bytes() })?;
            let graph = Graph::capture(|| ok(unsafe { nc_check_fp4_table(result.0) }))?;
            result.put(0, &[0xff; 128])?;
            graph.replay(&scratch, 0, 1)?;
            assert_eq!(result.words()?, [0; 32]);
        }
        Ok(())
    }
    #[test]
    #[ignore = "requires GB10"]
    fn nc_index_selection() -> Result<()> {
        unsafe extern "C" {
            fn nc_check_topk(s: Ptr, keys: *const u32, count: u32, result: *mut u32) -> i32;
        }
        let scratch = Buffer::new(unsafe { nc_temp_bytes() })?;
        for count in [
            2049u32, 4091, 8192, 9216, 9217, 16384, 32768, 65536, 131072, 131073, 196613, 262144,
        ] {
            for mask in [0, 15, u32::MAX] {
                let keys: Vec<_> = (0..count)
                    .map(|i| i.wrapping_mul(2654435761) & mask)
                    .collect();
                let mut expected: Vec<_> = (0..count).collect();
                expected.sort_by_key(|&i| std::cmp::Reverse(keys[i as usize]));
                expected.truncate(2048);
                expected.sort_unstable();
                let mut got = [0; 2048];
                ok(unsafe { nc_check_topk(scratch.0, keys.as_ptr(), count, got.as_mut_ptr()) })?;
                assert_eq!(got.as_slice(), expected);
            }
        }
        Ok(())
    }
    #[test]
    #[ignore = "requires GB10"]
    fn nc_recurrent_roundtrip() -> Result<()> {
        // Include all BF16 patterns, both signs of zero, exponent extremes,
        // and the inline and external exceptions with and without lane collisions.
        let mut words: Vec<_> = (0..=u16::MAX).collect();
        for start in 0..256 {
            for count in 0..=9 {
                let mut tile = [0x3c00u16; 256];
                for k in 0..count {
                    tile[(start + k * 37) % 256] = 0xb800;
                }
                words.extend(tile);
                // Stride 32 puts the first eight corrections in one lane.
                let mut tile = [0x3c00u16; 256];
                for k in 0..count {
                    tile[(start + k * 32 + k / 8) % 256] = 0xb800;
                }
                words.extend(tile);
            }
        }
        words.resize(words.len().next_multiple_of(3072), 0);
        let data: Vec<_> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let src = Buffer::new(data.len())?;
        src.put(0, &data)?;
        let tiles = words.len() / 256;
        let dst = Buffer::new((tiles * 130 + 8) * 4)?;
        let mut result = [0; 2];
        ok(unsafe { nc_encode11(src.0, dst.0, tiles.try_into()?, result.as_mut_ptr()) })?;
        assert_eq!(result[1], 0);
        assert!(result[0] as usize <= tiles * 40);
        Ok(())
    }
    #[test]
    #[ignore = "requires GB10"]
    fn nc_bf16_roundtrip() -> Result<()> {
        unsafe extern "C" {
            fn nc_unpack_test(data: Ptr, out: Ptr, count: i32, offsets: Ptr, width: i32) -> i32;
        }
        // All bit patterns, mixed fallback tiles and all 4096 compact codes
        // at each of the eight positions within a lane.
        let mut values: Vec<_> = (0..=u16::MAX).collect();
        for i in 0..4096u16 {
            // group 32 lanes in each plane
            for j in 0..8 {
                let index = i * 8 + j;
                let code = ((index / 256) * 32 + index % 32 + 37 * ((index / 32) % 8)) % 4096;
                values.push(((code & 2048) << 4) | ((108 << 7) + (code & 2047)));
            }
        }
        for lane in 0..256 {
            let mut tile = [0x3c00u16; 256];
            tile[lane] = 0x8000;
            values.extend(tile);
        }
        let bytes: Vec<_> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let count = values.len();
        let data = Buffer::new(bytes.len() + 4 * (count / 256 + 1))?;
        let out = Buffer::new(4 * count)?;
        data.put(0, &bytes)?;
        let data = Loader::compact(&data, count)?;
        ok(unsafe { nc_unpack_test(data.0, out.0, count as i32, null_mut(), 0) })?;
        for (a, b) in values.iter().zip(out.words()?) {
            assert_eq!(u32::from(*a) << 16, b);
        }
        // Exercise shifted columns with every BF16 pattern, plus tiles
        // that pack after centering widely different adjacent exponents.
        let width = 4096;
        let count = 3072 * width;
        let expected = |i: usize| {
            if i <= 65535 {
                i as u16
            } else {
                ((i % 256) as u16) << 7
            }
        };
        let bytes: Vec<_> = (0..count).flat_map(|i| expected(i).to_le_bytes()).collect();
        let data = Buffer::new(bytes.len() + 4 * (count / 256 + 1))?;
        data.put(0, &bytes)?;
        let offsets = Buffer::new(width)?;
        ok(unsafe { nc_center_columns(data.0, offsets.0, width as u32) })?;
        let tiles = count / 256;
        let packed = Buffer::new((tiles * 130 + 8) * 4)?;
        let mut result = [0; 2];
        ok(unsafe { nc_encode11(data.0, packed.0, tiles.try_into()?, result.as_mut_ptr()) })?;
        assert_eq!(result[1], 0);
        assert!((tiles * 90 + 8 + result[0] as usize) * 4 < bytes.len());
        let out = Buffer::new(count * 4)?;
        ok(unsafe { nc_unpack_test(packed.0, out.0, count as i32, offsets.0, width as i32) })?;
        for (i, word) in out.words()?.into_iter().enumerate() {
            assert_eq!((expected(i) as u32) << 16, word);
        }
        Ok(())
    }
    #[test]
    #[ignore = "requires NC_MODEL and NC_PP_TASKS from tools/nc_pp32.py DIR"]
    fn nc_prompt_speed() -> Result<()> {
        use std::time::Instant;
        unsafe extern "C" {
            fn nc_copy_logits(s: Ptr, host: *mut f32) -> i32;
        }
        let path = std::env::var_os("NC_MODEL").ok_or("NC_MODEL")?;
        let root = Path::new(&path);
        let tasks: [(String, String); 11] = serde_json::from_reader(std::fs::File::open(
            std::env::var_os("NC_PP_TASKS").ok_or("NC_PP_TASKS")?,
        )?)?;
        let t = Tekken::load(&root.join("tekken.json"))?;
        let mut loader = Loader::open(root)?;
        loader.context = SERVER_CONTEXT;
        loader.depth = decode_options(true, None, None).0;
        loader.bind(None)?;
        let mut engine = Session::new(loader, None)?;
        engine.graphs = Some([None, None]);
        for (turn, (body, task)) in tasks.iter().enumerate() {
            let n = if turn == 0 { 508 } else { 32768 };
            let mut ids = t.chat("", "low")?;
            assert_eq!(ids.pop(), Some(4));
            let suffix = t.encode(&format!("\n\n{task}"))?;
            let body = t.encode(body)?;
            ids.extend_from_slice(&body[..n - ids.len() - suffix.len() - 1]);
            ids.extend(suffix);
            ids.push(4);
            assert_eq!(ids.len(), n);
            engine.pos = 0;
            for stage in &engine.model.stages {
                if stage.mixer.as_ref().is_some_and(|m| !m.cq.is_null()) {
                    ok(unsafe { cudaMemset(stage.state, 0, nc_history_bytes()) })?;
                }
            }
            engine.token.words()?;
            let start = Instant::now();
            engine.prompt(&ids)?;
            engine.token.words()?;
            let elapsed = start.elapsed().as_secs_f64();
            let mut logits = vec![0f32; 262144];
            ok(unsafe { nc_copy_logits(engine.scratch.0, logits.as_mut_ptr()) })?;
            assert!(logits.iter().all(|v| v.is_finite()));
            let hash = logits.iter().fold(0xcbf29ce484222325u64, |h, x| {
                (h ^ u64::from(x.to_bits())).wrapping_mul(0x100000001b3)
            });
            eprintln!(
                "turn={turn} pp={n} ttft={elapsed:.4} tps={:.2} logits={hash:x}",
                n as f64 / elapsed
            );
        }
        Ok(())
    }
    #[test]
    #[ignore = "requires NC_MODEL and NC_TASKS synthetic JSON array"]
    fn nc_session_speed() -> Result<()> {
        use std::time::{Duration, Instant};
        let path = std::env::var_os("NC_MODEL").ok_or("NC_MODEL")?;
        let root = Path::new(&path);
        let tasks: [String; 6] = serde_json::from_reader(std::fs::File::open(
            std::env::var_os("NC_TASKS").ok_or("NC_TASKS")?,
        )?)?;
        let t = Tekken::load(&root.join("tekken.json"))?;
        let mut loader = Loader::open(root)?;
        let trace = std::env::var_os("NC_WEIGHT_TRAFFIC").is_some();
        let mut skipped = 0;
        weight_snapshot(trace, true)?;
        let ds = std::env::var_os("NC_DS_BENCH").is_some();
        if ds {
            loader.context = SERVER_CONTEXT;
        }
        loader.depth = std::env::var("NC_MTP_DEPTH")
            .ok()
            .map(|s| s.parse::<usize>())
            .transpose()?
            .unwrap_or_else(|| decode_options(ds, None, None).0);
        if loader.depth > 2 {
            return Err("invalid depth".into());
        }
        loader.bind(None)?;
        let mut engine = Session::new(loader, None)?;
        eprintln!(
            "device bytes {}",
            engine.model._buffers.iter().map(|b| b.1).sum::<usize>()
        );
        engine.graphs = Some([None, None]);
        let compare = engine.model.depth > 0 && std::env::var_os("NC_COMPARE_GREEDY").is_some();
        let mut turns = Vec::new();
        let mut total = 0;
        let mut duration = Duration::ZERO;
        let limits = if ds {
            [128, 256, 512, 256, 512, 256]
        } else {
            [32, 64, 128, 64, 128, 64]
        };
        for (turn, limit) in limits.into_iter().enumerate() {
            let encode = |text: &str| -> Result<Vec<u32>> {
                if turn == 0 {
                    return t.chat(text, "high");
                }
                let mut ids = vec![2, 3];
                ids.extend(t.encode(text)?);
                ids.push(4);
                Ok(ids)
            };
            let text = if ds {
                // Match session_bench.py's length tolerance using NC's own tokenizer.
                let (prefix, task) = tasks[turn].rsplit_once("\n\n").ok_or("missing task")?;
                if !prefix.is_ascii() {
                    return Err("expected synthetic ASCII records".into());
                }
                let target = [4096, 256, 512, 1024, 256, 128][turn];
                let (mut lo, mut hi) = (0, prefix.len());
                loop {
                    if lo > hi {
                        return Err("cannot size input".into());
                    }
                    let mid = (lo + hi) / 2;
                    let text = format!("{}\n\n{task}", &prefix[..mid]);
                    let n = encode(&text)?.len();
                    if n > target {
                        hi = mid.checked_sub(1).ok_or("too long")?;
                    } else if n + 8 < target {
                        lo = mid + 1;
                    } else {
                        break text;
                    }
                }
            } else {
                tasks[turn].clone()
            };
            let start = Instant::now();
            let ids = encode(&text)?;
            engine.prompt(&ids)?;
            let before = weight_snapshot(trace, true)?;
            let mut first = None;
            let mut output = Vec::with_capacity(limit);
            let emitted = engine.generate(limit, |id| {
                if compare {
                    output.push(id);
                }
                if id >= 1000 {
                    std::hint::black_box(t.token_bytes(id)?);
                }
                first.get_or_insert_with(Instant::now);
                Ok(())
            })?;
            let end = Instant::now();
            skipped += weight_snapshot(trace, true)? - before;
            if compare {
                turns.push((ids.clone(), limit, output));
            }
            let first = first.ok_or("empty turn")?;
            duration += end - first;
            total += emitted;
            eprintln!(
                "turn={} input={} output={emitted} ttft={:.3} decode_ns={}",
                turn + 1,
                ids.len(),
                (first - start).as_secs_f64(),
                (end - first).as_nanos()
            );
            if emitted == limit && turn < 5 {
                engine.step(None, false)?;
            }
        }
        weight_snapshot(trace, false)?;
        engine.report_weight_reads(total - 6, duration.as_secs_f64(), trace.then_some(skipped));
        eprintln!("accepted={} proposed={}", engine.accepted, engine.proposed);
        eprintln!(
            "total={total} decode_s={:.6} tps={:.3}",
            duration.as_secs_f64(),
            total as f64 / duration.as_secs_f64()
        );
        if compare {
            // Compare in memory only. Do not print or persist token IDs.
            engine.pos = 0;
            engine.model.depth = 0;
            engine.model.mtp = None;
            for stage in &engine.model.stages {
                if stage.mixer.as_ref().is_some_and(|m| !m.cq.is_null()) {
                    ok(unsafe { cudaMemset(stage.state, 0, nc_history_bytes()) })?;
                }
            }
            for (turn, (ids, limit, expected)) in turns.iter().enumerate() {
                engine.prompt(ids)?;
                let mut n = 0;
                let emitted = engine.generate(*limit, |id| {
                    if expected.get(n) != Some(&id) {
                        return Err("NC greedy mismatch".into());
                    }
                    n += 1;
                    Ok(())
                })?;
                assert_eq!(emitted, expected.len());
                if emitted == *limit && turn + 1 < turns.len() {
                    engine.step(None, false)?;
                }
            }
            eprintln!("NC greedy match {total} tokens");
        }
        Ok(())
    }
    #[test]
    #[ignore = "requires NC_MODEL and a local NC_REFERENCE file"]
    fn nc_fixed_sequence() -> Result<()> {
        use std::io::Read;
        unsafe extern "C" {
            fn nc_copy_logits(s: Ptr, host: *mut f32) -> i32;
        }
        let path = std::env::var_os("NC_MODEL").ok_or("NC_MODEL")?;
        let reference = std::env::var_os("NC_REFERENCE").ok_or("NC_REFERENCE")?;
        let record = std::env::var_os("NC_RECORD_REFERENCE").is_some();
        let mut file = if record {
            std::fs::File::create_new(reference)?
        } else {
            std::fs::File::open(reference)?
        };
        let mut loader = Loader::open(Path::new(&path))?;
        loader.bind(None)?;
        let mut engine = Session::new(loader, None)?;
        engine.graphs = Some([None, None]);
        let mut gpu = vec![0f32; 262144];
        let mut expected = vec![0u8; 262144 * 4];
        let ids: Vec<u32> = (0..32)
            .map(|i| if i == 0 { 1 } else { 1000 + i * 7919 })
            .collect();
        for pass in 0..if record { 1 } else { 2 } {
            if pass == 1 {
                use std::io::Seek;
                file.rewind()?;
                engine.pos = 0;
                for stage in &engine.model.stages {
                    if let Some(mix) = &stage.mixer {
                        let size = if mix.cq.is_null() {
                            2048 * 512 * 4
                        } else {
                            unsafe { nc_history_bytes() }
                        };
                        ok(unsafe { cudaMemset(stage.state, 0, size) })?;
                    }
                }
            }
            for i in 0..32 {
                let width = if pass == 0 {
                    32
                } else if i < 16 {
                    16
                } else {
                    4
                };
                if !record && (pass == 0 || i < 24) {
                    if i % width == 0 {
                        engine.prompt_batch(&ids[i..i + width], &|| false)?;
                    }
                    let m = &engine.model;
                    ok(unsafe {
                        nc_finish(
                            m.read,
                            m.norm,
                            m.head,
                            m.head_q8,
                            null_mut(),
                            engine.scratch.0,
                            engine.streams.0.byte_add(i % width * 9216 * 4),
                            engine.token.0,
                        )
                    })?;
                } else {
                    engine.step(Some(ids[i]), true)?;
                }
                ok(unsafe { nc_copy_logits(engine.scratch.0, gpu.as_mut_ptr()) })?;
                assert!(gpu.iter().all(|v| v.is_finite()));
                let bytes: Vec<_> = gpu.iter().flat_map(|v| v.to_le_bytes()).collect();
                if record {
                    file.write_all(&bytes)?;
                } else {
                    file.read_exact(&mut expected)?;
                    assert!(bytes == expected, "logits differ at position {i}");
                }
                let best = gpu.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                assert_eq!(
                    Some(engine.token.words()?[0] as usize),
                    gpu.iter().position(|&v| v == best)
                );
            }
        }
        Ok(())
    }
    #[cfg(feature = "nc-hip-server")]
    #[test]
    fn nc_decode_table() -> Result<()> {
        let rows: Vec<Vec<u32>> =
            serde_json::from_slice(include_bytes!("../nano-decode-profile.json"))?;
        assert!(
            rows.iter()
                .all(|r| r.iter().sum::<u32>().abs_diff(100_000_000) <= 256)
        );
        let mut budget = BankBudget::new((5058 + 1024) * MATRIX, true);
        budget.rank(rows, 0)?;
        let hot = budget.hot.unwrap();
        assert_eq!(
            hot.iter()
                .flat_map(|layer| &layer[0])
                .filter(|&&v| v)
                .count(),
            5058
        );
        assert!(hot.iter().all(|layer| !layer[1].contains(&true)));
        Ok(())
    }
    #[cfg(feature = "nc-hip-server")]
    #[test]
    fn nc_bank_priority() {
        let n = 512 * MATRIX;
        let mut b = BankBudget::new(3 * n, true);
        assert!(!b.take(n, false, false));
        assert!(b.take(n, false, true));
        assert!(!b.take(n, false, true));
        assert!(b.take(n, true, true));
        assert!(b.take(n, true, false));
        assert!(!b.take(n, true, false));
        assert!(!BankBudget::new(0, true).take(n, true, true));
        assert!(BankBudget::new(n, false).take(n, false, true));
    }
    #[cfg(feature = "nc-hip-server")]
    #[test]
    fn nc_global_rank() {
        let layers: Vec<_> = PATTERN
            .iter()
            .enumerate()
            .filter(|&(_, op)| *op == b'E')
            .map(|(i, _)| i - 1)
            .collect();
        let mut b = BankBudget::new((1024 + 3) * MATRIX, true);
        let mut rows = vec![vec![1; 512]; layers.len()];
        rows[0][12] = 10;
        rows[1][34] = 6;
        assert!(b.rank(vec![], 50).is_err());
        assert!(b.rank(rows.clone(), 101).is_err());
        b.rank(rows, 50).unwrap();
        let hot = b.hot.unwrap();
        assert!(hot[layers[0]][0][12] && hot[layers[0]][1][12]);
        assert!(hot[layers[1]][0][34]);
        assert_eq!(hot.iter().flatten().flatten().filter(|&&v| v).count(), 3);
    }
    #[test]
    fn edit_mapping() {
        assert_eq!(edit_index(12), None);
        assert_eq!(edit_index(14), Some(0));
        assert_eq!(edit_index(63), Some(27));
        assert_eq!(edit_index(64), None);
    }
    #[test]
    #[ignore = "requires complete NC weights and check_logits.py reference"]
    fn nc_bos_logits() -> Result<()> {
        unsafe extern "C" {
            fn nc_copy_logits(s: Ptr, host: *mut f32) -> i32;
        }
        let path = std::env::var_os("NC_MODEL").ok_or("NC_MODEL")?;
        let data = std::fs::read(std::env::var_os("NC_LOGITS").ok_or("NC_LOGITS")?)?;
        assert_eq!(data.len(), 262144 * 4);
        let cpu: Vec<f32> = data
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect();
        let mut loader = Loader::open(Path::new(&path))?;
        // Compare the original weights against the unquantized CPU reference.
        loader.low_bit = false;
        loader.fixed_q4 = FixedQ4::Off;
        loader.head_q8 = false;
        loader.extra = ExtraQ8::default();
        loader.bind(None)?;
        let mut engine = Session::new(loader, None)?;
        engine.step(Some(1), true)?;
        let mut gpu = vec![0f32; 262144];
        ok(unsafe { nc_copy_logits(engine.scratch.0, gpu.as_mut_ptr()) })?;
        let top = |values: &[f32]| {
            (0..values.len())
                .max_by(|&i, &j| values[i].total_cmp(&values[j]).then_with(|| j.cmp(&i)))
                .unwrap()
        };
        let mut diff = 0.;
        let mut base = 0.;
        for (&x, &y) in cpu.iter().zip(&gpu) {
            assert!(x.is_finite() && y.is_finite());
            diff += (f64::from(x) - f64::from(y)).powi(2);
            base += f64::from(x).powi(2);
        }
        let rel = (diff / base).sqrt();
        let greedy = engine.token.words()?[0] as usize;
        eprintln!(
            "BOS logit relative L2 {rel:e}, greedy match {}",
            greedy == top(&cpu)
        );
        assert!(rel < 0.001 && greedy == top(&cpu) && greedy == top(&gpu));
        Ok(())
    }

    #[test]
    #[ignore = "requires NC shard 1, GB10 and the NumPy attention reference"]
    fn nc_attention() -> Result<()> {
        let file = std::env::var_os("NC_SHARD").ok_or("NC_SHARD")?;
        let reference = std::fs::read(std::env::var_os("NC_ATTENTION").ok_or("NC_ATTENTION")?)?;
        let steps = [0, 1, 7, 8, 31, 255, 256, 2047];
        assert_eq!(reference.len(), steps.len() * 9216 * 4);
        let mut l = Loader {
            #[cfg(feature = "nc-hip-server")]
            budget: BankBudget::default(),
            #[cfg(feature = "nc-hip-server")]
            q8_dir: None,
            extra: ExtraQ8::default(),
            head_q8: false,
            fixed_q4: FixedQ4::Off,
            low_bit: false,
            shards: vec![Shard::open(Path::new(&file))?],
            buffers: vec![],
            upload: true,
            bytes: 0,
            context: 2048,
            depth: 0,
        };
        let mixer = l.mixer("layers.12", false)?;
        let edit = Adjustment::default();
        let scratch = Buffer::new(unsafe { nc_temp_bytes() })?;
        let cache = Buffer::new(2048 * 512 * 4)?;
        ok(unsafe { cudaMemset(cache.0, 0, cache.1) })?;
        let alternate = Buffer::new(cache.1)?;
        ok(unsafe { cudaMemset(alternate.0, 0, alternate.1) })?;
        let replay = Buffer::new(9216 * 4)?;
        let graph = Graph::capture(|| {
            ok(unsafe { nc_mixer(&mixer, &edit, scratch.0, replay.0, alternate.0, u32::MAX) })
        })?;
        for (pos, expected) in steps.into_iter().zip(reference.chunks_exact(9216 * 4)) {
            let input: Vec<_> = (0..9216)
                .map(|i| ((i * 29 + pos * 17) % 251) as f32 / 128. - 125. / 128.)
                .collect();
            let streams = Buffer::floats(&input)?;
            ok(unsafe { nc_mixer(&mixer, &edit, scratch.0, streams.0, cache.0, pos) })?;
            compare(&streams, expected)?;
            replay.put(
                0,
                &input
                    .iter()
                    .flat_map(|x| x.to_le_bytes())
                    .collect::<Vec<_>>(),
            )?;
            graph.replay(&scratch, pos, 1)?;
            assert!(replay.words()? == streams.words()?);
        }
        Ok(())
    }
    fn compare(streams: &Buffer, expected: &[u8]) -> Result<()> {
        let mut err = 0.;
        let mut energy = 0.;
        assert_eq!(streams.1, expected.len());
        for (bits, r) in streams.words()?.into_iter().zip(expected.chunks_exact(4)) {
            let value = f64::from(f32::from_le_bytes(r.try_into()?));
            err += (f64::from(f32::from_bits(bits)) - value).powi(2);
            energy += value * value;
        }
        let rel = (err / energy).sqrt();
        eprintln!("relative L2 {rel:e}");
        assert!(rel < 1e-4);
        Ok(())
    }
    #[test]
    #[ignore = "requires the NC first shard, GB10 and CPU reference"]
    fn nc_recurrent_prefix() -> Result<()> {
        let file = std::env::var_os("NC_SHARD").ok_or("NC_SHARD")?;
        let reference = std::fs::read(std::env::var_os("NC_REFERENCE").ok_or("NC_REFERENCE")?)?;
        assert_eq!(reference.len(), 6 * 3 * 9216 * 4);
        let mut l = Loader {
            #[cfg(feature = "nc-hip-server")]
            budget: BankBudget::default(),
            #[cfg(feature = "nc-hip-server")]
            q8_dir: None,
            extra: ExtraQ8::default(),
            head_q8: false,
            fixed_q4: FixedQ4::Off,
            low_bit: false,
            shards: vec![Shard::open(Path::new(&file))?],
            buffers: vec![],
            upload: true,
            bytes: 0,
            context: 2048,
            depth: 0,
        };
        let a = l.mixer("layers.0", true)?;
        let f = l.feed("layers.1", false)?;
        let b = l.mixer("layers.2", true)?;
        let edit = Adjustment::default();
        let scratch = Buffer::new(unsafe { nc_temp_bytes() })?;
        let states = [
            Buffer::new(unsafe { nc_history_bytes() })?,
            Buffer::new(unsafe { nc_history_bytes() })?,
        ];
        for h in &states {
            ok(unsafe { cudaMemset(h.0, 0, h.1) })?;
        }
        for step in 0..6 {
            let input: Vec<_> = (0..9216)
                .map(|i| (((i % 3072) * 29 + step * 17) % 251) as f32 / 128. - 125. / 128.)
                .collect();
            let streams = Buffer::floats(&input)?;
            for op in 0..3 {
                ok(unsafe {
                    match op {
                        0 => nc_mixer(&a, &edit, scratch.0, streams.0, states[0].0, step as u32),
                        1 => nc_feed(&f, &edit, scratch.0, streams.0),
                        _ => nc_mixer(&b, &edit, scratch.0, streams.0, states[1].0, step as u32),
                    }
                })?;
                let start = (step * 3 + op) * 9216 * 4;
                compare(&streams, &reference[start..start + 9216 * 4])?;
            }
        }
        Ok(())
    }
}
