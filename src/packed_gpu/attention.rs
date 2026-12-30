use std::{ffi::c_void, io, ops::Range};

use crate::gguf::{Gguf, TensorType};

use super::{
    ActivationRow, Buffer, GroupedProjection, PackedMatvec, QueryProjection, ResidentProjection,
    ds_gpu_pack_dense_q8, ds_gpu_rms_norm, ds_gpu_rms_pack_dense_q8, ds_gpu_two_input_dense_q8,
};

#[cfg(feature = "hip")]
mod index_window;
mod tensor;

const WIDTH: usize = 512;
const ROTARY_PAIRS: usize = 32;
const MAX_ROWS: usize = 262_149;
const MAX_DIRECT: usize = 512;
// Matches store_attention_value. The remaining local rows mirror the
// beginning of the ring so a 128-row window always stays contiguous.
const RING: usize = 384;
// The draft block can see five proposal rows beyond the target window.
const LOCAL_ROWS: usize = 517;
const TOP: usize = 512;
// Must match AttentionStoreRows in gpu/attention-kernel.h.
pub(crate) const MAX_KV_STORE_ROWS: usize = if cfg!(feature = "hip") { 16 } else { 8 };

pub(crate) type DeviceRotaryPhases = ([[f32; 2]; ROTARY_PAIRS], [[f32; 2]; ROTARY_PAIRS]);

unsafe extern "C" {
    fn ds_gpu_gather_attention_rows(
        src: *const c_void,
        keys: *mut c_void,
        values: *mut c_void,
        indices: *const u32,
        count: u32,
    ) -> i32;
    fn ds_gpu_store_half(dst: *mut c_void, src: *const c_void, n: u32) -> i32;
    fn ds_gpu_rectified_dot_scores(
        keys: *const c_void,
        query: *const c_void,
        weights: *const c_void,
        scores: *mut c_void,
        rows: u32,
        half: bool,
        wmma: bool,
        blocks: *const c_void,
        visible: u32,
    ) -> i32;
    fn ds_gpu_projection_pair(
        kind: u32,
        weights: *const c_void,
        first: *const c_void,
        second: *const c_void,
        first_output: *mut c_void,
        second_output: *mut c_void,
        rows_per_group: u32,
        columns: u32,
        groups: u32,
    ) -> i32;
    fn ds_gpu_store_compressed_rows(
        keys: *mut c_void,
        values: *mut c_void,
        row: *const c_void,
        capacity: u32,
        index: u32,
        count: u32,
        half_kv: bool,
    ) -> i32;
    fn ds_gpu_store_normalized_attention_row(
        keys: *mut c_void,
        values: *mut c_void,
        row: *const c_void,
        capacity: u32,
        index: u32,
        rotary: *const f32,
        weights: *const c_void,
        epsilon: f32,
        half_kv: bool,
    ) -> i32;
    fn ds_gpu_store_normalized_attention_rows(
        keys: *mut c_void,
        values: *mut c_void,
        rows: *const c_void,
        capacity: u32,
        start: u32,
        count: u32,
        rotary: *const f32,
        weights: *const c_void,
        epsilon: f32,
        half_kv: bool,
    ) -> i32;
    fn ds_gpu_attention_heads(
        output: *mut c_void,
        query: *const c_void,
        keys: *const c_void,
        values: *const c_void,
        compressed_keys: *const c_void,
        compressed_values: *const c_void,
        sinks: *const c_void,
        heads: u32,
        capacity: u32,
        rows: u32,
        compressed: u32,
        forward: *const f32,
        inverse: *const f32,
        sqrt_width: f32,
        half_kv: bool,
    ) -> i32;
    fn ds_gpu_tiled_attention_bytes(heads: u32, capacity: u32) -> usize;
    fn ds_gpu_attention_tiled(
        output: *mut c_void,
        query: *const c_void,
        values: *const c_void,
        compressed_values: *const c_void,
        sinks: *const c_void,
        scratch: *mut c_void,
        heads: u32,
        rows: u32,
        compressed: u32,
        forward: *const f32,
        inverse: *const f32,
        sqrt_width: f32,
        selected: *const u32,
        device: bool,
        wmma: bool,
    ) -> i32;
}

pub(crate) struct AttentionLayer {
    pub(crate) query: [String; 3],
    pub(crate) projection: [String; 2],
    pub(crate) kv_norm: Vec<f32>,
    pub(crate) sink: Vec<f32>,
    pub(crate) compressed_source: Option<usize>,
}

#[derive(Clone, Copy)]
pub(crate) struct AttentionGeometry {
    pub(crate) input: usize,
    pub(crate) heads: usize,
    pub(crate) width: usize,
    pub(crate) rows: usize,
    pub(crate) local_window: usize,
    pub(crate) grouped_output: (usize, usize),
    pub(crate) half_kv: bool,
}

pub(crate) struct AttentionStep<'a> {
    pub(crate) layer: usize,
    pub(crate) position: usize,
    pub(crate) compressed_rows: usize,
    pub(crate) device_selected: bool,
    pub(crate) selected: Option<&'a [u32]>,
    pub(crate) new_compressed: Option<&'a [f32]>,
    pub(crate) forward: &'a [[f32; 2]; ROTARY_PAIRS],
    pub(crate) inverse: &'a [[f32; 2]; ROTARY_PAIRS],
}

impl AttentionStep<'_> {
    fn selection(&self) -> io::Result<*const u32> {
        match self.selected {
            Some(ids)
                if ids.len() == self.compressed_rows.min(TOP)
                    && ids.iter().all(|&i| (i as usize) < self.compressed_rows) =>
            {
                Ok(ids.as_ptr())
            }
            None if self.compressed_rows <= TOP => Ok(std::ptr::null()),
            _ => Err(io::Error::other("invalid sparse attention selection")),
        }
    }
}

fn block_step(layer: usize, position: usize, phases: &DeviceRotaryPhases) -> AttentionStep<'_> {
    AttentionStep {
        layer,
        position,
        compressed_rows: 0,
        selected: None,
        device_selected: false,
        new_compressed: None,
        forward: &phases.0,
        inverse: &phases.1,
    }
}

#[derive(Clone, Copy)]
struct Layer {
    query: QueryProjection,
    output: GroupedProjection,
    compressed_source: Option<usize>,
}

#[derive(Clone, Copy)]
struct AttentionRun {
    layer: Layer,
    shape: AttentionGeometry,
    local: [*mut c_void; 2],
    compressed: [*mut c_void; 2],
    norm: *const c_void,
    tile_partials: *mut c_void,
}

type DevicePair = [*mut c_void; 2];

enum AttentionPairInput<'a> {
    Host(&'a [f32]),
    Residual(usize),
}

struct PairScratch {
    #[cfg(feature = "cuda")]
    tensor_prefill: bool,
    capacity: usize,
    buffer: Buffer,
    q8: Buffer,
    rank: usize,
    query: usize,
    input: usize,
}

impl PairScratch {
    fn reserve(
        shape: AttentionGeometry,
        rank: usize,
        capacity: usize,
        _tensor_prefill: bool,
    ) -> io::Result<Self> {
        let query = shape.heads * WIDTH;
        let (groups, output_rank) = shape.grouped_output;
        if query < groups * output_rank || shape.input < WIDTH {
            return Err(io::Error::other("invalid paired GPU attention geometry"));
        }
        let input = shape.input;
        let floats = capacity * (input + rank + WIDTH + query + query);
        Ok(Self {
            #[cfg(feature = "cuda")]
            tensor_prefill: _tensor_prefill,
            capacity,
            buffer: Buffer::new(floats * size_of::<f32>())?,
            q8: Buffer::new(capacity * query.max(input).max(rank).div_ceil(32) * 36)?,
            rank,
            query,
            input,
        })
    }

    fn pair(&self, at: usize, stride: usize) -> DevicePair {
        [at, at + stride].map(|offset| self.buffer.at(offset * size_of::<f32>()))
    }

    fn q8_pair(&self, columns: usize) -> io::Result<DevicePair> {
        let row_bytes = columns.div_ceil(32) * 36;
        self.q8.require("paired Q8_1 inputs", 2 * row_bytes)?;
        Ok([self.q8.address, self.q8.at(row_bytes)])
    }
}

struct KvBanks {
    buffer: Buffer,
    layout: Vec<(usize, usize)>, // byte offset and row capacity
    row_bytes: usize,
    transposed_keys: bool,
}

impl KvBanks {
    fn reserve(
        rows: usize,
        banks: usize,
        half_kv: bool,
        transposed_keys: bool,
    ) -> io::Result<Self> {
        Self::with_rows(&vec![rows; banks], half_kv, transposed_keys)
    }

    fn with_rows(rows: &[usize], half_kv: bool, transposed_keys: bool) -> io::Result<Self> {
        let row_bytes = WIDTH * if half_kv { 2 } else { 4 };
        let arrays = 1 + usize::from(transposed_keys);
        let mut bytes = 0;
        let layout = rows
            .iter()
            .map(|&capacity| {
                let offset = bytes;
                bytes += capacity * row_bytes * arrays;
                (offset, capacity)
            })
            .collect();
        Ok(Self {
            buffer: Buffer::new(bytes)?,
            layout,
            row_bytes,
            transposed_keys,
        })
    }

    fn bank(&self, index: usize) -> [*mut c_void; 2] {
        let (offset, rows) = self.layout[index];
        if self.transposed_keys {
            [
                self.buffer.at(offset),
                self.buffer.at(offset + rows * self.row_bytes),
            ]
        } else {
            [std::ptr::null_mut(), self.buffer.at(offset)]
        }
    }
}

pub(super) struct DeviceAttention {
    layers: Vec<Layer>,
    raw: KvBanks,
    compressed: Option<KvBanks>,
    gathered: Option<KvBanks>,
    aux: Buffer,
    options: AttentionGeometry,
    pair: Option<PairScratch>,
    block_queries: Option<Buffer>,
    tile_partials: Option<Buffer>,
}

impl PackedMatvec {
    fn supports_tiled_attention() -> bool {
        // CUDA builds target sm_121. The HIP kernel requires a 32-lane wave.
        cfg!(feature = "cuda") || Self::supports_wave32_matvec()
    }

    pub(crate) fn local_attention_bytes(&self) -> usize {
        self.attention.as_ref().map_or(0, |a| a.raw.buffer.bytes)
    }
    fn local_attention(&self, bytes: usize) -> io::Result<*mut c_void> {
        self.attention
            .as_ref()
            .filter(|a| a.raw.buffer.bytes == bytes)
            .map(|a| a.raw.buffer.address)
            .ok_or_else(|| io::Error::other("invalid local attention checkpoint"))
    }
    pub(crate) fn save_local_attention(&mut self, dst: &mut [u8]) -> io::Result<()> {
        self.download_bytes(
            self.local_attention(dst.len())?,
            dst.as_mut_ptr().cast(),
            dst.len(),
        )
    }
    pub(crate) fn restore_local_attention(&mut self, src: &[u8]) -> io::Result<()> {
        let dst = self.local_attention(src.len())?;
        super::check("restore local attention", unsafe {
            super::ds_gpu_upload(dst, src.as_ptr().cast(), src.len())
        })
    }

    pub(crate) fn enable_tiled_attention(&mut self) {
        self.tiled_attention = true;
    }

    pub(crate) fn attention_cache_bytes(&self) -> usize {
        self.attention.as_ref().map_or(0, |state| {
            state.raw.buffer.bytes
                + state.aux.bytes
                + state.gathered.as_ref().map_or(0, |kv| kv.buffer.bytes)
                + state.compressed.as_ref().map_or(0, |kv| kv.buffer.bytes)
        })
    }

    pub(crate) fn has_fp16_kv(&self) -> bool {
        self.attention
            .as_ref()
            .is_some_and(|state| state.options.half_kv)
    }

    pub(crate) fn tiled_attention_bytes(&self) -> usize {
        self.attention
            .as_ref()
            .and_then(|state| state.tile_partials.as_ref())
            .map_or(0, |buffer| buffer.bytes)
    }

    pub(crate) fn attention_pair_bytes(&self) -> usize {
        self.attention
            .as_ref()
            .and_then(|state| state.pair.as_ref())
            .map_or(0, |pair| pair.buffer.bytes + pair.q8.bytes)
    }

    pub(crate) fn reserve_attention_pair(&mut self) -> io::Result<()> {
        self.reserve_attention_window(2, false)
    }

    pub(crate) fn reserve_attention_window(
        &mut self,
        capacity: usize,
        tensor_prefill: bool,
    ) -> io::Result<()> {
        let max = if cfg!(feature = "cuda") && tensor_prefill {
            128
        } else {
            512
        };
        if !(2..=max).contains(&capacity) {
            return Err(io::Error::other("invalid attention window capacity"));
        }
        if let Some(state) = &mut self.attention {
            state.pair = Some(PairScratch::reserve(
                state.options,
                state.layers[0].query.rank,
                capacity,
                tensor_prefill,
            )?);
        }
        Ok(())
    }

    pub(crate) fn reserve_attention(
        &mut self,
        model: &Gguf,
        options: AttentionGeometry,
        definitions: &[AttentionLayer],
        compressed_rows: &[usize],
    ) -> io::Result<()> {
        if options.width != WIDTH
            || !(1..=MAX_ROWS).contains(&options.rows)
            || options.local_window == 0
            || options.local_window > 128
            || (!compressed_rows.is_empty() && options.rows > TOP && !options.half_kv)
            || compressed_rows
                .iter()
                .any(|&n| n == 0 || n > options.rows || (options.rows <= TOP && n != options.rows))
            || definitions.is_empty()
        {
            return Err(io::Error::other("invalid GPU attention geometry"));
        }
        let q_rows = options.heads * WIDTH;
        let mut layers = Vec::with_capacity(definitions.len());
        let mut weights = Vec::with_capacity(definitions.len() * (WIDTH + options.heads));
        for (layer, definition) in definitions.iter().enumerate() {
            if definition.kv_norm.len() != WIDTH
                || definition.sink.len() != options.heads
                || definition
                    .compressed_source
                    .is_some_and(|i| i >= compressed_rows.len())
            {
                return Err(io::Error::other("invalid GPU attention layer parameters"));
            }
            let [a, b, kv] = definition.query.each_ref().map(String::as_str);
            let [grouped, dense] = definition.projection.each_ref().map(String::as_str);
            let (Some(query), Some(output)) = (
                self.query_projection(model, [a, b, kv], layer, (q_rows, WIDTH), options.input)?,
                self.grouped_projection(
                    model,
                    (grouped, dense),
                    options.grouped_output,
                    q_rows,
                    options.input,
                )?,
            ) else {
                // CPU KV is required from position zero if any layer cannot use this path.
                return Ok(());
            };
            weights.extend_from_slice(&definition.kv_norm);
            weights.extend_from_slice(&definition.sink);
            layers.push(Layer {
                query,
                output,
                compressed_source: definition.compressed_source,
            });
        }
        let aux = Buffer::new(size_of_val(weights.as_slice()))?;
        self.upload_activation(aux.address, &weights)?;
        let local_rows = if options.rows > MAX_DIRECT {
            LOCAL_ROWS
        } else {
            options.rows
        };
        let sparse = options.rows > TOP && !compressed_rows.is_empty();
        let tile_partials =
            if self.tiled_attention && options.half_kv && Self::supports_tiled_attention() {
                let bytes = unsafe {
                    ds_gpu_tiled_attention_bytes(options.heads as u32, local_rows as u32)
                };
                (bytes != 0).then(|| Buffer::new(bytes)).transpose()?
            } else {
                None
            };
        let transposed = tile_partials.is_none();
        let raw = KvBanks::reserve(local_rows, layers.len(), options.half_kv, transposed)?;
        let compressed = (!compressed_rows.is_empty())
            .then(|| KvBanks::with_rows(compressed_rows, options.half_kv, transposed && !sparse))
            .transpose()?;
        let gathered = sparse
            .then(|| KvBanks::reserve(TOP, 1, true, transposed))
            .transpose()?;
        self.attention = Some(DeviceAttention {
            gathered,
            layers,
            raw,
            compressed,
            aux,
            options,
            pair: None,
            block_queries: None,
            tile_partials,
        });
        Ok(())
    }

    pub(crate) fn reserve_attention_block(&mut self, tokens: usize) -> io::Result<()> {
        let state = self
            .attention
            .as_mut()
            .ok_or_else(|| io::Error::other("GPU attention is not reserved"))?;
        if !(1..=state.options.rows).contains(&tokens) {
            return Err(io::Error::other("invalid GPU attention block size"));
        }
        state.block_queries = Some(Buffer::new(
            tokens * state.options.heads * WIDTH * size_of::<f32>(),
        )?);
        Ok(())
    }

    /// Normalize the projected rows in the current output buffer and write consecutive KV slots.
    pub(crate) fn commit_projected_attention_rows(
        &mut self,
        layer: usize,
        start: usize,
        phases: &[[[f32; 2]; ROTARY_PAIRS]],
        epsilon: f32,
    ) -> io::Result<()> {
        let first = phases
            .first()
            .ok_or_else(|| io::Error::other("empty GPU KV commit"))?;
        let step = AttentionStep {
            layer,
            position: start,
            compressed_rows: 0,
            selected: None,
            device_selected: false,
            new_compressed: None,
            forward: first,
            inverse: first,
        };
        let work = self.attention_run(&step)?;
        let count = phases.len();
        if count > MAX_KV_STORE_ROWS || count > work.shape.rows - start {
            return Err(io::Error::other("GPU KV commit exceeds the attention bank"));
        }
        self.output
            .require("projected attention rows", count * WIDTH * size_of::<f32>())?;
        self.store_local_batch(work, start, phases, self.output.address, epsilon)
    }

    fn store_local_batch(
        &mut self,
        work: AttentionRun,
        start: usize,
        phases: &[[[f32; 2]; ROTARY_PAIRS]],
        projected: *const c_void,
        epsilon: f32,
    ) -> io::Result<()> {
        let count = phases.len();
        let [keys, values] = work.local;
        self.launch("normalize and store local attention rows", |_| unsafe {
            ds_gpu_store_normalized_attention_rows(
                keys,
                values,
                projected,
                work.shape.rows as u32,
                start as u32,
                count as u32,
                phases.as_ptr().cast(),
                work.norm,
                epsilon,
                work.shape.half_kv,
            )
        })?;
        if let Some(profile) = &mut self.profile {
            profile.stats.attention_rounding.local_kv_fp16_rows +=
                count as u64 * u64::from(work.shape.half_kv);
        }
        Ok(())
    }

    /// Each query sees the committed prefix and every row of this block.
    /// When paired projection is available, two inputs can supply the first row
    /// and a shared unrotated projection for all other rows.
    pub(crate) fn attend_block_on_device(
        &mut self,
        layer: usize,
        start: usize,
        phases: &[DeviceRotaryPhases],
        inputs: &[f32],
        output: &mut [f32],
        epsilon: f32,
    ) -> io::Result<()> {
        let Some(first) = phases.first() else {
            return Err(io::Error::other("empty GPU attention block"));
        };
        let work = self.attention_run(&block_step(layer, start, first))?;
        let rows = start
            .checked_add(phases.len())
            .filter(|&end| end <= work.shape.rows)
            .ok_or_else(|| io::Error::other("GPU attention block exceeds KV capacity"))?;
        // Draft queries can see the whole proposal block and the preceding target window.
        let local = start.saturating_sub(work.shape.local_window)..rows;
        let width = work.shape.input;
        let paired_rows = if self.attention_pair_bytes() > 0 {
            phases.len() / 2 * 2
        } else {
            0
        };
        let shared_projection = paired_rows >= 2 && inputs.len() == 2 * width;
        let projected_rows = if shared_projection { 2 } else { phases.len() };
        if inputs.len() != projected_rows * width || output.len() != phases.len() * width {
            return Err(io::Error::other("invalid GPU attention block buffers"));
        }
        let queries = self
            .attention
            .as_ref()
            .and_then(|state| state.block_queries.as_ref())
            .ok_or_else(|| io::Error::other("GPU attention block is not reserved"))?;
        let stride = work.shape.heads * WIDTH * size_of::<f32>();
        queries.require("attention block queries", phases.len() * stride)?;
        let queries = queries.address.cast::<u8>();
        let input = self.input.address;
        let kv = self.output.address;
        let query_at = |i: usize| {
            queries
                .wrapping_add(i.min(projected_rows - 1) * stride)
                .cast()
        };
        if paired_rows > 0 {
            let scratch = self.attention_pair_scratch()?;
            let pair_input = scratch.pair(0, width);
            let low_rank = scratch.pair(2 * width, scratch.rank);
            let pair_kv = scratch.pair(2 * (width + scratch.rank), WIDTH);
            for i in (0..paired_rows.min(projected_rows)).step_by(2) {
                self.upload_activation(pair_input[0], &inputs[i * width..(i + 2) * width])?;
                self.project_attention_query_pair(
                    work.layer.query,
                    width,
                    pair_input,
                    (low_rank, pair_kv, [query_at(i), query_at(i + 1)]),
                    epsilon,
                )?;
                for (j, &kv) in pair_kv.iter().enumerate() {
                    self.store_local_kv(
                        work,
                        &block_step(layer, start + i + j, &phases[i + j]),
                        kv,
                        epsilon,
                    )?;
                }
            }
            if shared_projection {
                // Every mask position still has its own rotated key.
                for (i, phase) in phases.iter().enumerate().skip(projected_rows) {
                    self.store_local_kv(
                        work,
                        &block_step(layer, start + i, phase),
                        pair_kv[1],
                        epsilon,
                    )?;
                }
            }
        }
        for (i, (phase, row)) in phases
            .iter()
            .zip(inputs.chunks_exact(width))
            .enumerate()
            .skip(paired_rows)
        {
            self.upload_activation(input, row)?;
            self.enqueue_query_and_kv_to(
                work.layer.query,
                input,
                width,
                epsilon,
                [query_at(i), kv],
            )?;
            self.store_local_kv(work, &block_step(layer, start + i, phase), kv, epsilon)?;
        }
        if paired_rows > 0 {
            let scratch = self.attention_pair_scratch()?;
            let projected = scratch.pair(0, width);
            let buffer_start = 2 * (width + scratch.rank + WIDTH);
            let intermediate = scratch.pair(buffer_start, scratch.query);
            let attended = scratch.pair(buffer_start + 2 * scratch.query, scratch.query);
            for i in (0..paired_rows).step_by(2) {
                for (j, &attended) in attended.iter().enumerate() {
                    self.score_attention(
                        work,
                        &block_step(layer, start + i + j, &phases[i + j]),
                        query_at(i + j),
                        attended,
                        local.clone(),
                    )?;
                }
                self.finish_attention_pair(work.layer.output, attended, intermediate, projected)?;
                let out = &mut output[i * width..(i + 2) * width];
                self.download_bytes(projected[0], out.as_mut_ptr().cast(), size_of_val(out))?;
            }
        }
        for (i, (phase, out)) in phases
            .iter()
            .zip(output.chunks_exact_mut(width))
            .enumerate()
            .skip(paired_rows)
        {
            self.score_attention(
                work,
                &block_step(layer, start + i, phase),
                query_at(i),
                input,
                local.clone(),
            )?;
            self.enqueue_grouped_projection(work.layer.output)?;
            self.download_bytes(input, out.as_mut_ptr().cast(), size_of_val(out))?;
        }
        Ok(())
    }

    pub(crate) fn attend_on_device(
        &mut self,
        step: AttentionStep<'_>,
        input: &[f32],
        output: &mut [f32],
        epsilon: f32,
    ) -> io::Result<()> {
        if output.len() != input.len() {
            return Err(io::Error::other("invalid GPU attention buffers"));
        }
        self.enqueue_device_attention(step, ActivationRow::Host(input), epsilon)?;
        self.download_bytes(
            self.input.address,
            output.as_mut_ptr().cast(),
            size_of_val(output),
        )
    }

    pub(crate) fn attend_residual(
        &mut self,
        row: usize,
        part: usize,
        step: AttentionStep<'_>,
        epsilon: f32,
        strength: f32,
    ) -> io::Result<()> {
        self.enqueue_device_attention(step, ActivationRow::Residual(row), epsilon)?;
        self.remove_residual_directions(self.input.address, 1, self.residual_width(), strength)?;
        self.expand_residual(row, 1, part, self.input.address)
    }

    fn enqueue_device_attention(
        &mut self,
        step: AttentionStep<'_>,
        input: ActivationRow<'_>,
        epsilon: f32,
    ) -> io::Result<()> {
        let work = self.attention_run(&step)?;
        let q = self.output.address;
        let kv = self.output.at(work.shape.heads * WIDTH * size_of::<f32>());
        let attended = self.input.address;
        self.store_compressed(work, &step, attended)?;
        match input {
            ActivationRow::Host(input) => {
                if input.len() != work.shape.input {
                    return Err(io::Error::other("invalid GPU attention input"));
                }
                self.enqueue_normalized_query_and_kv(work.layer.query, input, epsilon)?;
            }
            ActivationRow::Residual(row) => self.enqueue_normalized_query_and_kv_from(
                work.layer.query,
                self.residual_hidden(row),
                work.shape.input,
                epsilon,
            )?,
        }
        self.compute_attention(work, &step, [q, kv, attended], epsilon)?;
        self.enqueue_grouped_projection(work.layer.output)
    }

    fn attention_run(&self, step: &AttentionStep<'_>) -> io::Result<AttentionRun> {
        let state = self
            .attention
            .as_ref()
            .ok_or_else(|| io::Error::other("GPU attention is not reserved"))?;
        let layer = *state
            .layers
            .get(step.layer)
            .ok_or_else(|| io::Error::other("GPU attention layer out of range"))?;
        let shape = state.options;
        if step.position >= shape.rows
            || step.compressed_rows
                > layer
                    .compressed_source
                    .map_or(0, |i| state.compressed.as_ref().unwrap().layout[i].1)
        {
            return Err(io::Error::other("invalid GPU attention step"));
        }
        let missing = [std::ptr::null_mut(); 2];
        let compressed = layer.compressed_source.map_or(missing, |index| {
            state
                .compressed
                .as_ref()
                .expect("reserved compressed banks")
                .bank(index)
        });
        Ok(AttentionRun {
            layer,
            shape,
            local: state.raw.bank(step.layer),
            compressed,
            tile_partials: state
                .tile_partials
                .as_ref()
                .map_or(std::ptr::null_mut(), |buffer| buffer.address),
            norm: state
                .aux
                .at(step.layer * (WIDTH + shape.heads) * size_of::<f32>()),
        })
    }

    fn store_compressed(
        &mut self,
        work: AttentionRun,
        step: &AttentionStep<'_>,
        scratch: *mut c_void,
    ) -> io::Result<()> {
        if let Some(extra) = step.new_compressed {
            if extra.len() != WIDTH || step.compressed_rows == 0 || work.compressed[1].is_null() {
                return Err(io::Error::other("invalid compressed GPU attention row"));
            }
            self.write_compressed(work, step.compressed_rows - 1, extra, scratch)?;
        }
        Ok(())
    }

    fn write_compressed(
        &mut self,
        work: AttentionRun,
        start: usize,
        rows: &[f32],
        scratch: *mut c_void,
    ) -> io::Result<()> {
        let count = rows.len() / WIDTH;
        let capacity = self
            .attention
            .as_ref()
            .and_then(|a| a.compressed.as_ref())
            .zip(work.layer.compressed_source)
            .map(|(banks, i)| banks.layout[i].1)
            .ok_or_else(|| io::Error::other("missing compressed bank"))?;
        self.upload_activation(scratch, rows)?;
        self.launch("store compressed attention rows", |_| unsafe {
            ds_gpu_store_compressed_rows(
                work.compressed[0],
                work.compressed[1],
                scratch,
                capacity as u32,
                start as u32,
                count as u32,
                work.shape.half_kv,
            )
        })?;
        if work.shape.half_kv
            && let Some(profile) = &mut self.profile
        {
            profile.stats.attention_rounding.compressed_kv_fp16_rows += count as u64;
        }
        Ok(())
    }

    fn compute_attention(
        &mut self,
        work: AttentionRun,
        step: &AttentionStep<'_>,
        [q, kv, attended]: [*mut c_void; 3],
        epsilon: f32,
    ) -> io::Result<()> {
        self.store_local_kv(work, step, kv, epsilon)?;
        let end = step.position + 1;
        let local = end.saturating_sub(work.shape.local_window)..end;
        self.score_attention(work, step, q, attended, local)
    }

    fn store_local_kv(
        &mut self,
        work: AttentionRun,
        step: &AttentionStep<'_>,
        kv: *const c_void,
        epsilon: f32,
    ) -> io::Result<()> {
        let [keys, values] = work.local;
        let capacity = work.shape.rows as u32;
        self.launch("normalize and store local attention row", |_| unsafe {
            ds_gpu_store_normalized_attention_row(
                keys,
                values,
                kv,
                capacity,
                step.position as u32,
                step.forward.as_ptr().cast(),
                work.norm,
                epsilon,
                work.shape.half_kv,
            )
        })?;
        if let Some(profile) = &mut self.profile {
            profile.stats.attention_rounding.local_kv_fp16_rows += u64::from(work.shape.half_kv);
        }
        Ok(())
    }

    fn score_attention(
        &mut self,
        work: AttentionRun,
        step: &AttentionStep<'_>,
        q: *const c_void,
        attended: *mut c_void,
        local: Range<usize>,
    ) -> io::Result<()> {
        let [keys, values] = work.local;
        let rows = local.len();
        let start = if work.shape.rows > MAX_DIRECT {
            if rows > LOCAL_ROWS - RING {
                return Err(io::Error::other("local attention window exceeds ring"));
            }
            local.start % RING
        } else {
            local.start
        };
        let item_bytes = if work.shape.half_kv {
            size_of::<u16>()
        } else {
            size_of::<f32>()
        };
        let values = values
            .cast::<u8>()
            .wrapping_add(start * WIDTH * item_bytes)
            .cast();
        let count = step.compressed_rows.min(TOP);
        let capacity = if work.shape.rows > MAX_DIRECT {
            LOCAL_ROWS
        } else {
            work.shape.rows
        } as u32;
        let mut direct = std::ptr::null();
        let [extra_keys, extra_values] = if count > 0 && work.shape.rows > TOP {
            let mut host = [0u32; TOP];
            let selected = if step.device_selected && !work.tile_partials.is_null() {
                self.index_row(step.position)?.cast::<u32>().cast_const()
            } else if step.device_selected {
                self.download_bytes(
                    self.index_row(step.position)?,
                    host.as_mut_ptr().cast(),
                    TOP * 4,
                )?;
                host.as_ptr()
            } else {
                step.selection()?
            };
            let bank = self
                .attention
                .as_ref()
                .and_then(|s| s.gathered.as_ref())
                .ok_or_else(|| io::Error::other("missing sparse attention scratch"))?
                .bank(0);
            if cfg!(feature = "hip") && !work.tile_partials.is_null() {
                direct = selected;
                work.compressed
            } else if bank[0].is_null() && selected.is_null() {
                work.compressed
            } else {
                self.launch("gather sparse attention", |_| unsafe {
                    ds_gpu_gather_attention_rows(
                        work.compressed[1],
                        bank[0],
                        bank[1],
                        selected,
                        count as u32,
                    )
                })?;
                bank
            }
        } else {
            work.compressed
        };
        let sinks = work.norm.cast::<f32>().wrapping_add(WIDTH);
        let tiled = !work.tile_partials.is_null();
        if tiled {
            self.launch("compute and merge GPU attention tiles", |gpu| unsafe {
                ds_gpu_attention_tiled(
                    attended,
                    q,
                    values,
                    extra_values,
                    sinks.cast(),
                    work.tile_partials,
                    work.shape.heads as u32,
                    rows as u32,
                    count as u32,
                    step.forward.as_ptr().cast(),
                    step.inverse.as_ptr().cast(),
                    (WIDTH as f32).sqrt(),
                    direct,
                    step.device_selected,
                    gpu.wmma_attention,
                )
            })?;
        } else {
            let keys = keys.cast::<u8>().wrapping_add(start * item_bytes).cast();
            self.launch("compute GPU attention heads", |_| unsafe {
                ds_gpu_attention_heads(
                    attended,
                    q,
                    keys,
                    values,
                    extra_keys,
                    extra_values,
                    sinks.cast(),
                    work.shape.heads as u32,
                    capacity,
                    rows as u32,
                    count as u32,
                    step.forward.as_ptr().cast(),
                    step.inverse.as_ptr().cast(),
                    (WIDTH as f32).sqrt(),
                    work.shape.half_kv,
                )
            })?;
        }
        if let Some(profile) = &mut self.profile {
            profile.stats.device_attention_calls += 1;
            profile.stats.tiled_attention_calls += u64::from(tiled);
            // Tiled attention launches a second kernel to merge the partials.
            profile.stats.kernel_calls += u64::from(tiled);
        }
        Ok(())
    }

    pub(crate) fn attend_pair_on_device(
        &mut self,
        steps: [AttentionStep<'_>; 2],
        activations: &[f32],
        output: &mut [f32],
        epsilon: f32,
    ) -> io::Result<()> {
        if output.len() != activations.len() {
            return Err(io::Error::other("invalid GPU attention pair output"));
        }
        let updated =
            self.enqueue_attention_pair(steps, AttentionPairInput::Host(activations), epsilon)?;
        self.download_bytes(updated[0], output.as_mut_ptr().cast(), size_of_val(output))
    }

    pub(crate) fn attend_residual_pair(
        &mut self,
        first: usize,
        part: usize,
        steps: [AttentionStep<'_>; 2],
        epsilon: f32,
        strength: f32,
    ) -> io::Result<()> {
        let updated =
            self.enqueue_attention_pair(steps, AttentionPairInput::Residual(first), epsilon)?;
        self.remove_residual_directions(
            updated[0],
            updated.len(),
            self.residual_width(),
            strength,
        )?;
        for (i, update) in updated.into_iter().enumerate() {
            self.expand_residual(first + i, 1, part, update)?;
        }
        Ok(())
    }

    fn enqueue_attention_pair(
        &mut self,
        steps: [AttentionStep<'_>; 2],
        inputs: AttentionPairInput<'_>,
        epsilon: f32,
    ) -> io::Result<DevicePair> {
        let [first, second] = &steps;
        let work = self.attention_run(first)?;
        if first.layer != second.layer || first.position + 1 != second.position {
            return Err(io::Error::other("invalid GPU attention pair"));
        }
        self.attention_run(second)?;
        let scratch = self.attention_pair_scratch()?;
        let output = scratch.pair(0, scratch.input);
        let mut offset = 2 * scratch.input;
        let mut next = |width| {
            let addresses = scratch.pair(offset, width);
            offset += 2 * width;
            addresses
        };
        let low_rank = next(scratch.rank);
        let kvs = next(WIDTH);
        let queries = next(scratch.query);
        let attended = next(scratch.query);
        let input = match inputs {
            AttentionPairInput::Host(activations) if activations.len() == 2 * work.shape.input => {
                self.upload_activation(output[0], activations)?;
                output
            }
            AttentionPairInput::Residual(row)
                if self.residual_rows().saturating_sub(row) >= 2
                    && self.residual_width() == work.shape.input =>
            {
                [self.residual_hidden(row), self.residual_hidden(row + 1)]
            }
            _ => return Err(io::Error::other("invalid GPU attention pair input")),
        };
        self.project_attention_query_pair(
            work.layer.query,
            work.shape.input,
            input,
            (low_rank, kvs, queries),
            epsilon,
        )?;
        for (index, step) in steps.iter().enumerate() {
            self.store_compressed(work, step, output[0])?;
            self.compute_attention(
                work,
                step,
                [queries[index], kvs[index], attended[index]],
                epsilon,
            )?;
        }
        // The head results are complete, so reuse query storage for the grouped intermediates.
        self.finish_attention_pair(work.layer.output, attended, queries, output)?;
        Ok(output)
    }

    fn project_attention_query_pair(
        &mut self,
        projection: QueryProjection,
        width: usize,
        input: DevicePair,
        (low_rank, kvs, queries): (DevicePair, DevicePair, DevicePair),
        epsilon: f32,
    ) -> io::Result<()> {
        let QueryProjection {
            q_a,
            q_b,
            kv,
            norm,
            rank,
        } = projection;
        if self.query_pair_supports_q8(q_a, kv) {
            for i in 0..2 {
                self.project_query_first_pair(input[i], width, [(q_a, low_rank[i]), (kv, kvs[i])])?;
            }
            if let Some(profile) = &mut self.profile {
                profile.stats.resident_weight_calls += 4;
                profile.stats.resident_weight_bytes += 2 * (q_a.bytes + kv.bytes);
            }
        } else {
            self.project_attention_pair(q_a, input, low_rank, width, 1)?;
            self.project_attention_pair(kv, input, kvs, width, 1)?;
        }
        if self.query_q8_input_for(q_b.kind).is_some() {
            let packed = self.attention_pair_scratch()?.q8_pair(rank)?;
            for (row, packed) in low_rank.into_iter().zip(packed) {
                self.launch("normalize and pack paired Q8_1 queries", |_| unsafe {
                    ds_gpu_rms_pack_dense_q8(row, norm, rank as u32, epsilon, packed)
                })?;
            }
            self.project_two_input_q8(q_b, packed[0], queries, rank, 1)?;
            if let Some(profile) = &mut self.profile {
                profile.stats.dense_q8_projections += 2;
                profile.stats.attention_rounding.q_b_q8_1 += 2;
            }
        } else if self.query_q8_input_for(q_b.kind).is_some() {
            for (row, query) in low_rank.into_iter().zip(queries) {
                self.project_normalized_q_b(q_b, row, norm, rank as u32, epsilon, query)?;
            }
            if let Some(profile) = &mut self.profile {
                profile.stats.resident_weight_calls += 2;
                profile.stats.resident_weight_bytes += 2 * q_b.bytes;
            }
        } else {
            for row in low_rank {
                self.launch("normalize paired low-rank query", |_| unsafe {
                    ds_gpu_rms_norm(row, norm, rank as u32, epsilon)
                })?;
            }
            self.project_attention_pair(q_b, low_rank, queries, rank, 1)?;
        }
        Ok(())
    }

    fn finish_attention_pair(
        &mut self,
        projection: GroupedProjection,
        attended: DevicePair,
        intermediate: DevicePair,
        output: DevicePair,
    ) -> io::Result<()> {
        let GroupedProjection {
            grouped,
            dense,
            columns,
            groups,
        } = projection;
        let rounded_a =
            self.project_attention_output_pair(grouped, attended, intermediate, columns, groups)?;
        let rounded_b =
            self.project_attention_output_pair(dense, intermediate, output, grouped.rows, 1)?;
        if let Some(profile) = &mut self.profile {
            profile.stats.device_attention_pairs += 1;
            profile.stats.attention_rounding.output_a_q8_1 += 2 * u64::from(rounded_a);
            profile.stats.attention_rounding.output_b_q8_1 += 2 * u64::from(rounded_b);
            profile.stats.dense_q8_projections += 2 * (u64::from(rounded_a) + u64::from(rounded_b));
        }
        Ok(())
    }

    fn attention_pair_scratch(&self) -> io::Result<&PairScratch> {
        self.attention
            .as_ref()
            .and_then(|state| state.pair.as_ref())
            .ok_or_else(|| io::Error::other("GPU attention pair is not reserved"))
    }

    fn project_attention_output_pair(
        &mut self,
        matrix: ResidentProjection,
        input: DevicePair,
        output: DevicePair,
        columns: usize,
        groups: usize,
    ) -> io::Result<bool> {
        if !self.q8_attention_output || self.dense_q8_input_for(matrix.kind).is_none() {
            self.project_attention_pair(matrix, input, output, columns, groups)?;
            return Ok(false);
        }
        if Self::supports_dense_q8(matrix.kind) {
            let width = columns * groups;
            let packed = self.attention_pair_scratch()?.q8_pair(width)?;
            for (input, packed) in input.into_iter().zip(packed) {
                self.launch("pack paired Q8_1 attention inputs", |_| unsafe {
                    ds_gpu_pack_dense_q8(input, packed, width as u32)
                })?;
            }
            self.project_two_input_q8(matrix, packed[0], output, columns, groups)?;
            return Ok(true);
        }
        for (input, output) in input.into_iter().zip(output) {
            self.project_dense_q8(matrix, input, output, columns, groups)?;
        }
        if let Some(profile) = &mut self.profile {
            profile.stats.resident_weight_calls += 2;
            profile.stats.resident_weight_bytes += 2 * matrix.bytes;
        }
        Ok(true)
    }

    fn project_two_input_q8(
        &mut self,
        matrix: ResidentProjection,
        packed: *const c_void,
        output: DevicePair,
        columns: usize,
        groups: usize,
    ) -> io::Result<()> {
        #[cfg(feature = "cuda")]
        let compact = self.compact_attention(matrix, packed, output, columns, groups, 2)?;
        #[cfg(feature = "hip")]
        let compact = false;
        if !compact {
            self.launch("project two Q8_1 inputs with shared weights", |_| unsafe {
                ds_gpu_two_input_dense_q8(
                    matrix.kind as u32,
                    matrix.weights,
                    packed,
                    output[0],
                    output[1],
                    (matrix.rows / groups) as u32,
                    columns as u32,
                    groups as u32,
                )
            })?;
        }
        if let Some(profile) = &mut self.profile {
            profile.stats.resident_weight_calls += 1;
            profile.stats.resident_weight_bytes += matrix.bytes;
        }
        Ok(())
    }

    fn project_attention_pair(
        &mut self,
        matrix: ResidentProjection,
        input: DevicePair,
        output: DevicePair,
        columns: usize,
        groups: usize,
    ) -> io::Result<()> {
        let rows = (matrix.rows / groups) as u32;
        let width = columns as u32;
        self.launch("launch paired attention projection", |_| unsafe {
            ds_gpu_projection_pair(
                matrix.kind as u32,
                matrix.weights,
                input[0],
                input[1],
                output[0],
                output[1],
                rows,
                width,
                groups as u32,
            )
        })?;
        if let Some(profile) = &mut self.profile {
            profile.stats.resident_weight_calls += 1;
            profile.stats.resident_weight_bytes += matrix.bytes;
        }
        Ok(())
    }
}

/// One sorted list of eight-key blocks per query, or an empty slice for dense scoring.
#[derive(Clone, Copy)]
pub(crate) struct IndexRows<'a> {
    pub(crate) visible: usize,
    pub(crate) blocks: &'a [u32],
    device: Option<(&'a Buffer, usize)>,
}

/// The same queries revisit their candidate lists across several source layers.
/// Compare the actual IDs, since an edited prefix may reuse a position.
pub(crate) struct IndexMap {
    buffer: Buffer,
    shadow: Vec<u32>,
}

impl IndexMap {
    pub(crate) fn reserve(entries: usize) -> io::Result<Self> {
        Ok(Self {
            buffer: Buffer::new(entries * size_of::<u32>())?,
            shadow: vec![u32::MAX; entries],
        })
    }
}

impl<'a> IndexRows<'a> {
    pub(crate) fn new(visible: usize, blocks: &'a [u32]) -> Self {
        Self {
            visible,
            blocks,
            device: None,
        }
    }

    pub(crate) fn stage(
        mut self,
        gpu: &mut PackedMatvec,
        map: &'a mut IndexMap,
        first: usize,
    ) -> io::Result<Self> {
        let Some(dst) = map.shadow.get_mut(first..first + self.blocks.len()) else {
            // A group crossing the ring boundary uses the per-launch scratch.
            return Ok(self);
        };
        let offset = first * size_of::<u32>();
        if dst != self.blocks {
            dst.fill(u32::MAX);
            gpu.upload_values(map.buffer.at(offset), self.blocks)?;
            dst.copy_from_slice(self.blocks);
        }
        self.device = Some((&map.buffer, offset));
        Ok(self)
    }

    pub(crate) fn group(self, queries: usize, range: Range<usize>) -> Self {
        if self.blocks.is_empty() {
            return self;
        }
        let width = self.blocks.len() / queries;
        let start = range.start * width;
        Self {
            visible: self.visible - queries + range.end,
            blocks: &self.blocks[start..range.end * width],
            device: self
                .device
                .map(|(buffer, offset)| (buffer, offset + start * size_of::<u32>())),
        }
    }

    pub(crate) fn count(self, queries: usize) -> usize {
        if self.blocks.is_empty() {
            self.visible
        } else {
            self.blocks.len() / queries * 8
        }
    }

    pub(super) fn upload(
        self,
        gpu: &mut PackedMatvec,
        queries: usize,
        buffer: *mut c_void,
        bytes: usize,
    ) -> io::Result<*const c_void> {
        if self.blocks.is_empty() {
            return Ok(std::ptr::null());
        }
        if queries == 0
            || queries > self.visible
            || !self.blocks.len().is_multiple_of(queries)
            || (self.device.is_none() && size_of_val(self.blocks) > bytes)
        {
            return Err(io::Error::other("invalid index block map"));
        }
        if let Some((storage, offset)) = self.device {
            storage.require("index map", offset + size_of_val(self.blocks))?;
            return Ok(storage.at(offset));
        }
        gpu.upload_values(buffer, self.blocks)?;
        Ok(buffer)
    }
}

impl From<usize> for IndexRows<'_> {
    fn from(visible: usize) -> Self {
        Self {
            visible,
            blocks: &[],
            device: None,
        }
    }
}

/// Storage for 32-head sparse routing independent of the attention projections.
pub(crate) struct IndexKeys {
    #[cfg(feature = "hip")]
    window: Option<Buffer>,
    half: bool,
    keys: Buffer,
    scores: Buffer,
}
impl IndexKeys {
    pub(crate) fn reserve(rows: usize, half: bool) -> io::Result<Self> {
        Ok(Self {
            half,
            #[cfg(feature = "hip")]
            window: None,
            keys: Buffer::new(rows * 128 * if half { 2 } else { 4 })?,
            scores: Buffer::new(rows * 4)?,
        })
    }
    pub(crate) fn store(
        &self,
        gpu: &mut PackedMatvec,
        index: usize,
        key: &[f32],
    ) -> io::Result<()> {
        if key.len() != 128 || index >= self.scores.bytes / 4 {
            return Err(io::Error::other("invalid sparse key"));
        }
        self.store_batch(gpu, index, key)
    }
    pub(crate) fn scores(
        &self,
        gpu: &mut PackedMatvec,
        q: &[f32],
        w: &[f32],
        out: &mut [f32],
        plan: IndexRows<'_>,
    ) -> io::Result<()> {
        if plan.visible > self.scores.bytes / 4
            || plan.count(1) != out.len()
            || q.len() != 32 * 128
            || w.len() != 32
            || out.is_empty()
            || size_of_val(out) > self.scores.bytes
        {
            return Err(io::Error::other("invalid sparse queries"));
        }
        gpu.input.require("sparse queries", size_of_val(q))?;
        gpu.output.require("sparse weights", size_of_val(w))?;
        gpu.upload_activation(gpu.input.address, q)?;
        gpu.upload_activation(gpu.output.address, w)?;
        let map = plan.upload(
            gpu,
            1,
            gpu.output.at(size_of_val(w)),
            gpu.output.bytes - size_of_val(w),
        )?;
        gpu.launch("score index keys", |gpu| unsafe {
            ds_gpu_rectified_dot_scores(
                self.keys.address,
                gpu.input.address,
                gpu.output.address,
                self.scores.address,
                out.len() as u32,
                self.half,
                gpu.wmma_index,
                map,
                plan.visible as u32,
            )
        })?;
        gpu.download_bytes(
            self.scores.address,
            out.as_mut_ptr().cast(),
            size_of_val(out),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::packed_gpu::{check, ds_gpu_download, ds_gpu_upload};

    #[test]
    #[ignore = "requires the configured GPU"]
    fn compressed_banks_use_independent_capacities() -> io::Result<()> {
        let banks = KvBanks::with_rows(&[513, 513, 513, 1027], true, false)?;
        assert_eq!(banks.buffer.bytes, (513 * 3 + 1027) * 1024);
        for i in 0..4 {
            assert_eq!(banks.bank(i)[1], banks.buffer.at(i * 513 * 1024));
        }
        Ok(())
    }

    #[cfg(feature = "hip")]
    #[test]
    #[ignore = "requires the configured GPU"]
    fn long_index_preserves_weighted_head_rounding() -> io::Result<()> {
        let mut gpu = PackedMatvec::new(4, 128 * 1024, 4096)?.with_expert_scratch(4096, 128, 7)?;
        gpu.reserve_prefill(16, 4096, false)?;
        let mut seed = 17u32;
        let mut data = |n| {
            (0..n)
                .map(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    (seed as i32) as f32 / i32::MAX as f32
                })
                .collect::<Vec<_>>()
        };
        let n = 28035;
        let bank = IndexKeys::reserve(n, false)?;
        bank.store_batch(&mut gpu, 0, &data(n * 128))?;
        let q = data(8 * 4096);
        let w = data(8 * 32);
        let dense = bank.score_batch(&mut gpu, &q, &w, n.into())?;
        // Four queries per call force the original reduction.
        for i in [0, 4] {
            let reference = bank.score_batch(
                &mut gpu,
                &q[i * 4096..(i + 4) * 4096],
                &w[i * 32..(i + 4) * 32],
                n.into(),
            )?;
            assert!(
                reference
                    .iter()
                    .zip(&dense[i * n..])
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
        }
        let blocks: Vec<u32> = (0..8).flat_map(|_| (0..2047).chain([3504])).collect();
        let compact = bank.score_batch(&mut gpu, &q, &w, IndexRows::new(n, &blocks))?;
        for (i, &score) in compact.iter().enumerate() {
            let row = i / 16384;
            let key = blocks[i / 8] as usize * 8 + i % 8;
            assert_eq!(
                score.to_bits(),
                dense[row * n + key.min(n - 8 + row)].to_bits()
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires the configured GPU"]
    fn compact_index_matches_dense_scores() -> io::Result<()> {
        let mut gpu = PackedMatvec::new(4, 128 * 1024, 4096)?.with_expert_scratch(4096, 128, 3)?;
        gpu.reserve_prefill(5, 4096, false)?;
        let data = |n| {
            (0..n)
                .map(|i: usize| (i.wrapping_mul(100019) % 1031) as f32 / 515. - 1.)
                .collect::<Vec<_>>()
        };
        let q = data(4096 * 5);
        let w = data(32 * 5);
        for half in [false, true] {
            let bank = IndexKeys::reserve(262144, half)?;
            bank.store_batch(&mut gpu, 0, &data(262144 * 128))?;
            for matrix in [false, true] {
                if matrix && !cfg!(feature = "hip") {
                    continue;
                }
                gpu.wmma_index = matrix;
                // Force multiple launches and distinct maps across a partial final block.
                let n = 57343;
                let blocks: Vec<u32> = (0..5)
                    .flat_map(|i| (0..2047).map(move |b| b * 3 + i).chain([7167]))
                    .collect();
                let dense = bank.score_batch(&mut gpu, &q, &w, n.into())?;
                let plan = IndexRows::new(n, &blocks);
                let compact = bank.score_batch(&mut gpu, &q, &w, plan)?;
                let mut cache = IndexMap::reserve(blocks.len() + 2048)?;
                for offset in [0, 0, 2048, 0, 4096] {
                    let staged = plan.stage(&mut gpu, &mut cache, offset)?;
                    let actual = bank.score_batch(&mut gpu, &q, &w, staged)?;
                    assert_eq!(actual, compact);
                    let suffix = bank.score_batch(
                        &mut gpu,
                        &q[2 * 4096..],
                        &w[2 * 32..],
                        staged.group(5, 2..5),
                    )?;
                    assert_eq!(suffix, compact[2 * 16384..]);
                }
                for (i, &score) in compact.iter().enumerate() {
                    let query = i / 16384;
                    let key = blocks[i / 8] as usize * 8 + i % 8;
                    assert_eq!(
                        score.to_bits(),
                        dense[query * n + key.min(n - 5 + query)].to_bits()
                    );
                }
                for n in [16385, 32768, 131072, 262144] {
                    let blocks: Vec<u32> = (0..2048)
                        .map(|b| (b * ((n - 1) / 8) / 2047) as u32)
                        .collect();
                    let plan = IndexRows::new(n, &blocks);
                    let mut dense = vec![0.; n];
                    let mut compact = vec![0.; 16384];
                    bank.scores(&mut gpu, &q[..4096], &w[..32], &mut dense, n.into())?;
                    bank.scores(&mut gpu, &q[..4096], &w[..32], &mut compact, plan)?;
                    for (i, &score) in compact.iter().enumerate() {
                        let key = blocks[i / 8] as usize * 8 + i % 8;
                        assert_eq!(score.to_bits(), dense[key.min(n - 1)].to_bits());
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires the configured GPU"]
    fn verification_index_scores_match_scalar_prefixes() -> io::Result<()> {
        let mut gpu = PackedMatvec::new(4, 4096, 512)?.with_expert_scratch(4096, 128, 7)?;
        gpu.reserve_prefill(5, 4096, false)?;
        let mut state = 7331u32;
        let mut data = |n: usize| {
            (0..n)
                .map(|_| {
                    state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                    state as i32 as f32 / 2147483648.
                })
                .collect::<Vec<_>>()
        };
        let keys = data(517 * 128);
        let q = data(5 * 4096);
        let w = data(5 * 32);
        for half in [false, true] {
            let bank = IndexKeys::reserve(517, half)?;
            bank.store_batch(&mut gpu, 0, &keys)?;
            for matrix in [false, true] {
                if matrix && !cfg!(feature = "hip") {
                    continue;
                }
                gpu.wmma_index = matrix;
                let all = bank.score_batch(&mut gpu, &q, &w, 517.into())?;
                for i in 0..5 {
                    let mut single = vec![0.; 513 + i];
                    bank.scores(
                        &mut gpu,
                        &q[i * 4096..(i + 1) * 4096],
                        &w[i * 32..(i + 1) * 32],
                        &mut single,
                        (513 + i).into(),
                    )?;
                    for (a, b) in single.iter().zip(&all[i * 517..]) {
                        assert_eq!(a.to_bits(), b.to_bits());
                    }
                }
            }
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires GB10"]
    fn tensor_index_handles_half_keys_and_trailing_blocks() -> io::Result<()> {
        let mut gpu = PackedMatvec::new(4, 4096, 512)?.with_expert_scratch(4096, 128, 7)?;
        gpu.reserve_prefill(16, 4096, false)?;
        const ROWS: usize = 139;
        let mut seed = 29u32;
        let mut data = |n: usize| {
            (0..n)
                .map(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    seed as i32 as f32 / 2147483648.
                })
                .collect::<Vec<_>>()
        };
        let keys = data(ROWS * 128);
        let q = data(16 * 4096);
        let w = data(16 * 32);
        let blocks = (0..16).flat_map(|i| [0, i + 1, 17]).collect::<Vec<u32>>();
        for half in [false, true] {
            let bank = IndexKeys::reserve(ROWS, half)?;
            bank.store_batch(&mut gpu, 0, &keys)?;
            for plan in [ROWS.into(), IndexRows::new(ROWS, &blocks)] {
                gpu.k_tensor_prefill = false;
                let reference = bank.score_batch(&mut gpu, &q, &w, plan)?;
                gpu.k_tensor_prefill = true;
                let actual = bank.score_batch(&mut gpu, &q, &w, plan)?;
                let diff = actual
                    .iter()
                    .zip(&reference)
                    .map(|(a, b)| (a - b).powi(2))
                    .sum::<f32>();
                let norm = reference.iter().map(|v| v * v).sum::<f32>();
                assert!(
                    diff < norm * 1e-6,
                    "relative index error {}",
                    (diff / norm).sqrt()
                );
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires the configured GPU"]
    fn gpu_index_preserves_head_order_and_masks_partial_batches() -> io::Result<()> {
        let mut gpu = PackedMatvec::new(4, 32 * 128, 32)?;
        // Exercise full tiles followed by a partial tile on both backends.
        const ROWS: usize = 17;
        let keys = IndexKeys::reserve(ROWS, false)?;
        // Small integers make the reference independent of FMA contraction.
        let queries: Vec<_> = (0..32 * 128)
            .map(|i| ((i * 7 + i / 128) % 11) as f32 - 5.)
            .collect();
        let weights: Vec<_> = (0..32).map(|h| (h % 7) as f32 - 2.).collect();
        let mut expected = Vec::new();
        for row in 0..ROWS {
            let key: Vec<_> = (0..128)
                .map(|i| ((row + i * 13) % 17) as f32 - 8.)
                .collect();
            keys.store(&mut gpu, row, &key)?;
            let score = queries
                .chunks_exact(128)
                .zip(&weights)
                .map(|(q, w)| {
                    let dot = q.iter().zip(&key).map(|(x, y)| x * y).sum::<f32>();
                    dot.max(0.) * w
                })
                .sum::<f32>();
            expected.push(score);
        }
        {
            // No expert cache is needed to compare the strided score kernel.
            let qs: Vec<f32> = (0..5)
                .flat_map(|i| queries.iter().map(move |v| v * (i + 1) as f32))
                .collect();
            let ws: Vec<f32> = (0..5)
                .flat_map(|i| weights.iter().map(move |w| w - i as f32))
                .collect();
            let device = |data: &[f32]| -> io::Result<Buffer> {
                let b = Buffer::new(size_of_val(data))?;
                check("upload test index input", unsafe {
                    ds_gpu_upload(b.address, data.as_ptr().cast(), b.bytes)
                })?;
                Ok(b)
            };
            let q = device(&qs)?;
            let w = device(&ws)?;
            let out = Buffer::new(5 * ROWS * 4)?;
            let mut actual = [0f32; 5 * ROWS];
            unsafe {
                check(
                    "batched index scores",
                    super::super::prefill::ds_gpu_index_scores(
                        keys.keys.address,
                        q.address,
                        w.address,
                        out.address,
                        ROWS as u32,
                        5,
                        false,
                        false,
                        std::ptr::null(),
                        ROWS as u32,
                    ),
                )?;
                check(
                    "read batched scores",
                    ds_gpu_download(actual.as_mut_ptr().cast(), out.address, out.bytes),
                )?;
            }
            for i in 0..5 {
                let mut single = [0.; ROWS];
                keys.scores(
                    &mut gpu,
                    &qs[i * 4096..(i + 1) * 4096],
                    &ws[i * 32..(i + 1) * 32],
                    &mut single,
                    ROWS.into(),
                )?;
                assert_eq!(single, actual[i * ROWS..(i + 1) * ROWS]);
            }
        }
        for (half, wmma) in [(false, false), (true, false), (true, true), (false, true)] {
            if wmma && !cfg!(feature = "hip") {
                continue;
            }
            gpu.wmma_index = wmma;
            let keys = IndexKeys::reserve(ROWS, half)?;
            for row in 0..ROWS {
                let key: Vec<_> = (0..128)
                    .map(|i| ((row + i * 13) % 17) as f32 - 8.)
                    .collect();
                keys.store(&mut gpu, row, &key)?;
            }
            for count in 1..=ROWS {
                let mut actual = vec![0.; count];
                keys.scores(&mut gpu, &queries, &weights, &mut actual, count.into())?;
                assert_eq!(actual, &expected[..count]);
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires the configured GPU"]
    fn gpu_index_and_gather_reach_the_last_context_row() -> io::Result<()> {
        const N: usize = 262144;
        let mut gpu = PackedMatvec::new(4, 4096, 512)?;
        let keys = IndexKeys::reserve(N, false)?;
        let mut scores = vec![0.; N];
        keys.store(&mut gpu, 0, &[-1.; 128])?;
        keys.store(&mut gpu, N - 1, &[1.; 128])?;
        keys.scores(&mut gpu, &[1.; 4096], &[1.; 32], &mut scores, N.into())?;
        assert_eq!(scores[0], 0.);
        assert_eq!(scores[N - 1], 4096.);
        let src = KvBanks::reserve(N, 1, true, false)?;
        let dst = KvBanks::reserve(512, 1, true, true)?;
        let [k, v] = dst.bank(0);
        let src = src.bank(0)[1];
        let mut pair = [1.; 2 * WIDTH];
        pair[..WIDTH].fill(-1.);
        gpu.upload_activation(gpu.input.address, &pair)?;
        check("store final compressed rows", unsafe {
            ds_gpu_store_compressed_rows(
                std::ptr::null_mut(),
                src,
                gpu.input.address,
                N as u32,
                N as u32 - 2,
                2,
                true,
            )
        })?;
        check("gather final compressed row", unsafe {
            ds_gpu_gather_attention_rows(src, k, v, &(N as u32 - 1), 1)
        })?;
        let mut row = [0u16; 512];
        gpu.download_bytes(v, row.as_mut_ptr().cast(), 1024)?;
        assert_eq!(row, [0x3c00; 512]);
        gpu.download_bytes(
            k.cast::<u8>().wrapping_add(511 * 1024).cast(),
            row.as_mut_ptr().cast(),
            2,
        )?;
        assert_eq!(row[0], 0x3c00);
        Ok(())
    }

    #[cfg(feature = "hip")]
    #[test]
    #[ignore = "requires the configured GPU"]
    fn sparse_tiles_match_gathered_rows_bitwise() -> io::Result<()> {
        const HEADS: usize = 16;
        let mut gpu = PackedMatvec::new(4, HEADS * WIDTH, HEADS * WIDTH)?;
        let kv = KvBanks::reserve(512, 2, true, false)?;
        let src = kv.bank(0)[1];
        let gathered = kv.bank(1)[1];
        let data: Vec<u16> = (0..512 * WIDTH)
            .map(|i| 0x2400 + ((i * 107 + i / WIDTH * 93) % 5001) as u16)
            .collect();
        check("upload compressed test values", unsafe {
            super::super::ds_gpu_upload(src, data.as_ptr().cast(), size_of_val(data.as_slice()))
        })?;
        let selected: Vec<u32> = (0..512).map(|i| (i * 307 + 7) % 512).collect();
        let scratch = Buffer::new(unsafe { ds_gpu_tiled_attention_bytes(HEADS as u32, 512) })?;
        let phases = [[0.0f32, 1.0]; ROTARY_PAIRS];
        let query: Vec<f32> = (0..HEADS * WIDTH)
            .map(|i| (i % 157) as f32 * 0.007 - 0.5)
            .collect();
        gpu.upload_activation(gpu.input.address, &query)?;
        for count in [1, 15, 17, 224, 225, 226, 512] {
            check("gather selected test values", unsafe {
                ds_gpu_gather_attention_rows(
                    src,
                    std::ptr::null_mut(),
                    gathered,
                    selected.as_ptr(),
                    count,
                )
            })?;
            let mut run = |values, ids, heads: usize, wmma: bool| -> io::Result<Vec<u32>> {
                for h in (0..HEADS).step_by(heads) {
                    check("run attention tiles", unsafe {
                        ds_gpu_attention_tiled(
                            gpu.output.at(h * WIDTH * 4),
                            gpu.input.at(h * WIDTH * 4),
                            src,
                            values,
                            gpu.input.at(h * 4),
                            scratch.address,
                            heads as u32,
                            127,
                            count,
                            phases.as_ptr().cast(),
                            phases.as_ptr().cast(),
                            (WIDTH as f32).sqrt(),
                            ids,
                            false,
                            wmma,
                        )
                    })?;
                }
                let mut bits = vec![0u32; HEADS * WIDTH];
                gpu.download_bytes(
                    gpu.output.address,
                    bits.as_mut_ptr().cast(),
                    size_of_val(bits.as_slice()),
                )?;
                Ok(bits)
            };
            // Four heads force the single-head path even for long sequences.
            let expected = run(gathered, std::ptr::null(), 4, false)?;
            assert!(expected == run(gathered, std::ptr::null(), HEADS, false)?);
            let direct = run(src, selected.as_ptr(), HEADS, false)?;
            let approx = run(src, selected.as_ptr(), HEADS, true)?;
            for (&a, b) in expected.iter().zip(approx) {
                assert!((f32::from_bits(a) - f32::from_bits(b)).abs() < 0.0001);
            }
            assert!(expected == direct, "sparse count {count}");
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires the configured GPU"]
    fn gpu_paired_q8_attention_projection_preserves_each_input_bitwise() -> io::Result<()> {
        const COLUMNS: usize = 256;
        const ROWS: usize = 17;
        const GROUPS: usize = 3;
        const INPUTS: usize = COLUMNS * GROUPS;
        const OUTPUTS: usize = ROWS * GROUPS;
        let inputs: Vec<f32> = (0..2 * INPUTS)
            .map(|i| ((i * 29 % 127) as f32 - 63.0) * 0.012)
            .collect();
        let mut gpu = PackedMatvec::new(4, inputs.len(), 2 * OUTPUTS)?;
        gpu.reserve_dense_q8_input(inputs.len())?;
        gpu.pack_dense_q8_rows(&inputs)?;
        let packed = gpu.dense_q8_input.as_ref().unwrap();
        let packed_rows = [packed.address, packed.at(INPUTS / 32 * 36)];
        let output = [
            gpu.output.address,
            gpu.output.at(OUTPUTS * size_of::<f32>()),
        ];
        for (kind, block_bytes, blocks, scale_offset) in [
            (TensorType::Q8_0, 34, COLUMNS / 32, 0),
            (TensorType::Q4K, 144, COLUMNS / 256, 0),
            #[cfg(feature = "hip")]
            (TensorType::Q5K, 176, COLUMNS / 256, 0),
            (TensorType::Q6K, 210, COLUMNS / 256, 208),
        ] {
            let mut data: Vec<u8> = (0..OUTPUTS * blocks * block_bytes)
                .map(|i| (i * 23 + i / 29) as u8)
                .collect();
            for block in data.chunks_exact_mut(block_bytes) {
                block[scale_offset..scale_offset + 2].copy_from_slice(&0x2890_u16.to_le_bytes());
                if matches!(kind, TensorType::Q4K | TensorType::Q5K) {
                    block[2..4].copy_from_slice(&0x2290_u16.to_le_bytes());
                }
            }
            let weights = Buffer::new(data.len())?;
            check("upload paired attention test weights", unsafe {
                ds_gpu_upload(weights.address, data.as_ptr().cast(), weights.bytes)
            })?;
            for (packed, dst) in packed_rows.into_iter().zip(output) {
                check("project one attention test input", unsafe {
                    super::super::ds_gpu_grouped_dense_q8(
                        kind as u32,
                        weights.address,
                        packed,
                        dst,
                        ROWS as u32,
                        COLUMNS as u32,
                        GROUPS as u32,
                    )
                })?;
            }
            let mut expected = [0.0; 2 * OUTPUTS];
            gpu.download(&mut expected)?;
            gpu.project_two_input_q8(
                ResidentProjection {
                    kind,
                    weights: weights.address,
                    bytes: weights.bytes,
                    rows: OUTPUTS,
                },
                packed_rows[0],
                output,
                COLUMNS,
                GROUPS,
            )?;
            let mut actual = [0.0; 2 * OUTPUTS];
            gpu.download(&mut actual)?;
            assert_eq!(
                actual.map(f32::to_bits),
                expected.map(f32::to_bits),
                "{kind:?}"
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires the configured GPU"]
    fn gpu_attention_reads_only_visible_local_rows_and_all_512_compressed_rows() -> io::Result<()> {
        const HEADS: usize = 8;
        const CAPACITY: usize = 512;
        const RAW_START: usize = 384;
        let mut gpu = PackedMatvec::new(4, HEADS * WIDTH, HEADS * WIDTH)?;
        let mut query = vec![0.0; HEADS * WIDTH];
        for (index, head) in query.chunks_exact_mut(WIDTH).enumerate() {
            head[0] = index as f32 - 3.0;
        }
        gpu.upload_activation(gpu.input.address, &query)?;
        let norm = Buffer::new((WIDTH + HEADS) * size_of::<f32>())?;
        gpu.upload_activation(norm.address, &[0.0; WIDTH + HEADS])?;
        let rows = Buffer::new(4 * WIDTH * size_of::<f32>())?;
        let values = [32.0_f32, 1.0, 2.0, 8.0];
        let mut data = [0.0; 4 * WIDTH];
        for (row, value) in data.chunks_exact_mut(WIDTH).zip(values) {
            row[0] = value;
        }
        gpu.upload_activation(rows.address, &data)?;
        let projection = ResidentProjection {
            kind: TensorType::F32,
            weights: std::ptr::null(),
            bytes: 0,
            rows: 0,
        };
        let layer = Layer {
            query: QueryProjection {
                q_a: projection,
                q_b: projection,
                kv: projection,
                norm: std::ptr::null(),
                rank: 0,
            },
            output: GroupedProjection {
                grouped: projection,
                dense: projection,
                columns: 0,
                groups: 0,
            },
            compressed_source: Some(0),
        };
        let phases = [[0.0, 1.0]; ROTARY_PAIRS];
        let mut step = AttentionStep {
            layer: 0,
            position: CAPACITY - 1,
            compressed_rows: CAPACITY,
            selected: None,
            device_selected: false,
            new_compressed: None,
            forward: &phases,
            inverse: &phases,
        };
        let mut modes = vec![(false, false), (true, false)];
        if PackedMatvec::supports_tiled_attention() {
            modes.push((true, true));
        }
        for (half, tiled) in modes {
            let banks = KvBanks::reserve(CAPACITY, 2, half, !tiled)?;
            let local = banks.bank(0);
            let compressed = banks.bank(1);
            for j in 0..CAPACITY {
                for (bank, row) in [
                    (local, usize::from(j >= RAW_START)),
                    (compressed, 2 + usize::from(j + 1 == CAPACITY)),
                ] {
                    check("populate attention test bank", unsafe {
                        ds_gpu_store_compressed_rows(
                            bank[0],
                            bank[1],
                            rows.at(row * WIDTH * size_of::<f32>()),
                            CAPACITY as u32,
                            j as u32,
                            1,
                            half,
                        )
                    })?;
                }
            }
            let partials = tiled
                .then(|| {
                    Buffer::new(unsafe {
                        ds_gpu_tiled_attention_bytes(HEADS as u32, CAPACITY as u32)
                    })
                })
                .transpose()?;
            let work = AttentionRun {
                shape: AttentionGeometry {
                    input: WIDTH,
                    heads: HEADS,
                    width: WIDTH,
                    rows: CAPACITY,
                    local_window: 128,
                    grouped_output: (0, 0),
                    half_kv: half,
                },
                layer,
                local,
                compressed,
                norm: norm.address,
                tile_partials: partials
                    .as_ref()
                    .map_or(std::ptr::null_mut(), |buf| buf.address),
            };
            // A partial tile can straddle the local/compressed boundary. The
            // final compressed key has a distinct value and must stay masked
            // until its row is visible.
            for (raw, extra) in [(1, 0), (15, 18), (128, 0), (128, 511), (128, 512)] {
                step.compressed_rows = extra;
                gpu.score_attention(
                    work,
                    &step,
                    gpu.input.address,
                    gpu.output.address,
                    CAPACITY - raw..CAPACITY,
                )?;
                let mut actual = vec![0.0; HEADS * WIDTH];
                gpu.download(&mut actual)?;
                for (index, head) in actual.chunks_exact(WIDTH).enumerate() {
                    let q = f64::from(query[index * WIDTH]);
                    let exp = |value: f64| (q * value / (WIDTH as f64).sqrt()).exp();
                    let local = raw as f64 * exp(1.);
                    let common = extra.min(CAPACITY - 1) as f64 * exp(2.);
                    let last = if extra == CAPACITY { exp(8.) } else { 0. };
                    let expected = (local + 2. * common + 8. * last) / (1. + local + common + last);
                    assert!(
                        (f64::from(head[0]) - expected).abs() < 3e-5,
                        "half={half} tiled={tiled} raw={raw} extra={extra} head={index} got {} expected {expected}",
                        head[0]
                    );
                    assert!(head[1..].iter().all(|&value| value == 0.0));
                }
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires the configured GPU"]
    fn gpu_batched_attention_store_preserves_keys_and_values_bitwise() -> io::Result<()> {
        const CAPACITY: usize = 1024;
        const COUNT: usize = 6;
        let rows: Vec<f32> = (0..COUNT * WIDTH)
            .map(|i| ((i * 47 % 157) as f32 - 78.0) * 0.013)
            .collect();
        let norm: Vec<f32> = (0..WIDTH).map(|i| 0.65 + (i % 19) as f32 * 0.037).collect();
        let phases: [[[f32; 2]; ROTARY_PAIRS]; COUNT] = std::array::from_fn(|row| {
            std::array::from_fn(|pair| {
                let angle = ((row + 1) * (pair + 1)) as f32 * 0.0081;
                [angle.sin(), angle.cos()]
            })
        });
        let input = Buffer::new(size_of_val(rows.as_slice()))?;
        let weights = Buffer::new(size_of_val(norm.as_slice()))?;
        for (buffer, data) in [(&input, rows.as_slice()), (&weights, norm.as_slice())] {
            check("upload batched attention test data", unsafe {
                ds_gpu_upload(buffer.address, data.as_ptr().cast(), buffer.bytes)
            })?;
        }
        for half in [true, false] {
            let bytes = CAPACITY * WIDTH * if half { 2 } else { 4 };
            let keys = Buffer::new(bytes)?;
            let values = Buffer::new(bytes)?;
            let store = |start: usize, batch: bool| -> io::Result<Vec<u8>> {
                let mut readback = vec![0; 2 * bytes];
                for buffer in [&keys, &values] {
                    check("initialize KV test buffer", unsafe {
                        ds_gpu_upload(buffer.address, readback.as_ptr().cast(), bytes)
                    })?;
                }
                if batch {
                    check("store normalized attention test batch", unsafe {
                        ds_gpu_store_normalized_attention_rows(
                            keys.address,
                            values.address,
                            input.address,
                            CAPACITY as u32,
                            start as u32,
                            COUNT as u32,
                            phases.as_ptr().cast(),
                            weights.address,
                            1e-6,
                            half,
                        )
                    })?;
                } else {
                    for (row, phase) in phases.iter().enumerate() {
                        check("store normalized attention test row", unsafe {
                            ds_gpu_store_normalized_attention_row(
                                keys.address,
                                values.address,
                                input.at(row * WIDTH * size_of::<f32>()),
                                CAPACITY as u32,
                                (start + row) as u32,
                                phase.as_ptr().cast(),
                                weights.address,
                                1e-6,
                                half,
                            )
                        })?;
                    }
                }
                for (buffer, target) in [&keys, &values]
                    .into_iter()
                    .zip(readback.chunks_exact_mut(bytes))
                {
                    check("download KV test buffer", unsafe {
                        ds_gpu_download(target.as_mut_ptr().cast(), buffer.address, bytes)
                    })?;
                }
                Ok(readback)
            };
            for start in [RING - 2, LOCAL_ROWS - 4] {
                let actual = store(start, true)?;
                assert_eq!(store(start, false)?, actual);
                let values = &actual[bytes..];
                let stride = bytes / CAPACITY;
                let row = |j: usize| &values[j * stride..(j + 1) * stride];
                for i in 0..COUNT {
                    let index = (start + i) % RING;
                    assert!(row(index).iter().any(|&b| b != 0));
                    if index + RING < LOCAL_ROWS {
                        assert_eq!(row(index), row(index + RING));
                    }
                }
                assert!(values[LOCAL_ROWS * stride..].iter().all(|&b| b == 0));
            }
        }
        Ok(())
    }
}

impl IndexKeys {
    pub(crate) fn store_batch(
        &self,
        gpu: &mut PackedMatvec,
        first: usize,
        keys: &[f32],
    ) -> io::Result<()> {
        if !keys.len().is_multiple_of(128) || first + keys.len() / 128 > self.scores.bytes / 4 {
            return Err(io::Error::other("invalid sparse key batch"));
        }
        if !self.half {
            return gpu.upload_activation(self.keys.at(first * 128 * 4), keys);
        }
        let capacity = gpu.input.bytes / 4;
        if capacity == 0 {
            return Err(io::Error::other("missing half key scratch"));
        }
        for (i, chunk) in keys.chunks(capacity).enumerate() {
            gpu.upload_activation(gpu.input.address, chunk)?;
            gpu.launch("store half keys", |g| unsafe {
                ds_gpu_store_half(
                    self.keys.at((first * 128 + i * capacity) * 2),
                    g.input.address,
                    chunk.len() as u32,
                )
            })?;
        }
        Ok(())
    }
    pub(crate) fn projected_scores(
        &self,
        gpu: &mut PackedMatvec,
        projections: (&Gguf, [&str; 2]),
        inputs: Range<usize>,
        low: super::IndexLow<'_>,
        phases: &[[[f32; 2]; 32]],
        (scores, plan): (&mut [f32], IndexRows<'_>),
    ) -> io::Result<bool> {
        let n = inputs.len();
        if n == 0
            || plan.visible == 0
            || plan.visible > self.scores.bytes / 4
            || scores.len() != n * plan.count(n)
        {
            return Err(io::Error::other("invalid sparse index length"));
        }
        let (model, names) = projections;
        if !gpu.project_index_queries(model, names, inputs, low, phases)? {
            return Ok(false);
        }
        gpu.score_device_index(self.keys.address, scores, plan, self.half, n)?;
        Ok(true)
    }

    pub(crate) fn score_batch(
        &self,
        gpu: &mut PackedMatvec,
        q: &[f32],
        w: &[f32],
        plan: IndexRows<'_>,
    ) -> io::Result<Vec<f32>> {
        if q.len() < 4096 || plan.visible == 0 || plan.visible > self.scores.bytes / 4 {
            return Err(io::Error::other("invalid sparse index length"));
        }
        let n = q.len() / 4096;
        let mut output = vec![0.; n * plan.count(n)];
        gpu.score_index_queries(self.keys.address, q, w, &mut output, plan, self.half)?;
        Ok(output)
    }
}

impl PackedMatvec {
    pub(crate) fn clear_local_suffix(&self, first: usize) -> io::Result<()> {
        unsafe extern "C" {
            fn ds_gpu_zero(dst: *mut c_void, bytes: usize) -> i32;
        }
        let raw = &self
            .attention
            .as_ref()
            .ok_or_else(|| io::Error::other("missing local KV"))?
            .raw;
        let &(offset, _) = raw
            .layout
            .get(first)
            .ok_or_else(|| io::Error::other("invalid KV suffix"))?;
        super::check("clear upper local KV", unsafe {
            ds_gpu_zero(raw.buffer.at(offset), raw.buffer.bytes - offset)
        })
    }
}

impl PackedMatvec {
    pub(crate) fn has_device_selection(&self) -> bool {
        self.index_rows.is_some()
    }

    fn index_row(&self, pos: usize) -> io::Result<*mut c_void> {
        Ok(self
            .index_rows
            .as_ref()
            .ok_or_else(|| io::Error::other("missing GPU index rows"))?
            .at(pos % 128 * TOP * 4))
    }
}
