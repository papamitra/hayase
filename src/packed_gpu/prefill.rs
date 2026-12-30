#[cfg(feature = "hip")]
pub(super) mod gemm;
mod router;
#[cfg(feature = "hip")]
mod shared;
#[cfg(test)]
use super::ds_gpu_upload;
#[cfg(feature = "hip")]
use std::time::Instant;
use std::{ffi::c_void, io, ops::Range};

use crate::gguf::{Gguf, TensorType};
#[cfg(feature = "hip")]
use crate::profile::elapsed_ns;

use super::{
    Buffer, Claim, Expert, MAX_EXPERT_BATCH, MAX_Q8_BATCH, PackedMatvec, check, matrix_bytes,
};

#[derive(Clone, Copy)]
#[repr(C)]
pub(crate) struct PrefillUse {
    pub(crate) token: u32,
    pub(crate) slot: u32,
    pub(crate) scale: f32,
}

#[derive(Clone)]
pub(crate) struct PrefillExpert<'a> {
    pub(crate) expert: Expert<'a>,
    pub(crate) uses: Range<usize>,
}

pub(crate) enum ExpertInputs<'a> {
    Host(&'a [f32]),
    /// Rows still in the activation buffer from the router.
    Routed(usize),
    /// The batch router already uploaded these rows into prefill scratch.
    PrefillRouted(usize),
    /// Residual rows whose shared contributions and Q8 inputs are already queued.
    SharedReady(usize),
    /// Contiguous rows from the device-resident residual streams.
    Residual {
        rows: usize,
        verification: bool,
    },
}

#[derive(Clone, Copy)]
#[repr(C)]
struct Q8ExpertPair {
    weights: [*const c_void; 3],
    uses: [PrefillUse; 2],
    hidden_slot: u32,
    count: u32,
}

const _: () = assert!(size_of::<Q8ExpertPair>() == 56);

unsafe extern "C" {
    fn ds_gpu_quantize_routed_q8_1(
        input: *const c_void,
        output: *mut c_void,
        columns: u32,
        tokens: u32,
        dst: *mut c_void,
        uses: *const PrefillUse,
        count: u32,
    ) -> i32;
    #[cfg(feature = "hip")]
    fn ds_gpu_try_ordered_down(
        kind: u32,
        weights: *const c_void,
        input: *const c_void,
        output: *mut c_void,
        uses: *const c_void,
        rows: u32,
        columns: u32,
        tokens: u32,
        scratch: *mut c_void,
        bytes: usize,
        used: *mut bool,
    ) -> i32;
    fn ds_gpu_quantize_expert_q8(
        input: *const c_void,
        output: *mut c_void,
        columns: u32,
        tokens: u32,
    ) -> i32;
    fn ds_gpu_quantize_expert_q8_1(
        input: *const c_void,
        output: *mut c_void,
        columns: u32,
        tokens: u32,
    ) -> i32;
    fn ds_gpu_prefill_expert_q8(
        kind: u32,
        weights: *const c_void,
        up: *const c_void,
        input: *const c_void,
        output: *mut c_void,
        uses: *const c_void,
        rows: u32,
        columns: u32,
        tokens: u32,
        down: bool,
        scratch: *mut c_void,
        scratch_bytes: usize,
        wmma: bool,
        reuse: bool,
        wide_gate: bool,
    ) -> i32;
    fn ds_gpu_batched_expert_q8(
        kind: u32,
        pairs: *const Q8ExpertPair,
        count: u32,
        input: *const c_void,
        output: *mut c_void,
        rows: u32,
        columns: u32,
        down: bool,
        wide_iq_gate: bool,
    ) -> i32;
    fn ds_gpu_prefill_matvec(
        kind: u32,
        weights: *const c_void,
        input: *const c_void,
        output: *mut c_void,
        uses: *const c_void,
        rows: u32,
        columns: u32,
        tokens: u32,
        down: bool,
        wave32: bool,
        tensor: bool,
    ) -> i32;
    fn ds_gpu_prefill_activation(
        gate: *mut c_void,
        up: *const c_void,
        uses: *const c_void,
        width: u32,
        tokens: u32,
    ) -> i32;
    fn ds_gpu_prefill_gate_up(
        kind: u32,
        gate: *const c_void,
        up: *const c_void,
        input: *const c_void,
        hidden: *mut c_void,
        uses: *const c_void,
        rows: u32,
        columns: u32,
        tokens: u32,
        tensor: bool,
    ) -> i32;
    fn ds_gpu_zero(dst: *mut c_void, bytes: usize) -> i32;
    #[cfg(feature = "cuda")]
    fn ds_gpu_sum_short_routes(
        output: *mut c_void,
        parts: *const c_void,
        width: u32,
        tokens: u32,
        routes: u32,
        active: u64,
    ) -> i32;
    fn ds_gpu_sum_prefill_experts(
        output: *mut c_void,
        parts: *const c_void,
        scales: *const c_void,
        width: u32,
        tokens: u32,
        contributions: u32,
    ) -> i32;
}

#[cfg(feature = "hip")]
unsafe extern "C" {
    fn ds_gpu_loan_fence() -> i32;
}

pub(super) struct PrefillScratch {
    #[cfg(feature = "hip")]
    worker: Option<shared::Worker>,
    #[cfg(feature = "hip")]
    loan_rows: Option<usize>,
    #[cfg(feature = "hip")]
    loan_active: bool,
    slots: Buffer,
    scales: Buffer,
    pub(super) input: Buffer,
    gate: Buffer,
    pub(super) up: Buffer,
    pub(super) contributions: Buffer,
    pub(super) output: Buffer,
    tokens: usize,
    chunk: usize,
    dim: usize,
    width: usize,
    routes: usize,
    q8: Option<ExpertQ8Scratch>,
}

#[cfg(feature = "cuda")]
mod graph;

struct ExpertQ8Scratch {
    #[cfg(feature = "cuda")]
    graph: Option<graph::Graph>,
    input: Buffer,
    hidden: Buffer,
}

impl ExpertQ8Scratch {
    fn reserve(tokens: usize, dim: usize, width: usize) -> io::Result<Self> {
        if !dim.is_multiple_of(32) || !width.is_multiple_of(32) {
            return Err(io::Error::other(
                "Q8 expert activations require widths divisible by 32",
            ));
        }
        let allocate = |columns| Buffer::new(tokens * (columns / 32) * 36);
        Ok(Self {
            #[cfg(feature = "cuda")]
            graph: (tokens >= 3).then(graph::Graph::new).transpose()?,
            input: allocate(dim)?,
            hidden: allocate(width)?,
        })
    }

    fn bytes(&self) -> usize {
        self.input.bytes + self.hidden.bytes
    }
}

fn supports_q8_expert(kind: TensorType) -> bool {
    use TensorType::{Iq1M, Iq1S, Iq2S, Iq2Xs, Iq2Xxs, Iq3Xxs, MxFp4, Q2K, Q4K, Q8_0};
    matches!(
        kind,
        Iq1M | Iq1S | Iq2S | Iq2Xs | Iq2Xxs | Iq3Xxs | MxFp4 | Q2K | Q4K | Q8_0
    )
}

#[derive(Clone, Copy)]
struct WorkBuffers {
    input: *const c_void,
    gate: *mut c_void,
    up: *mut c_void,
    up_bytes: usize,
    contributions: *mut c_void,
    uses: *const c_void,
    dim: usize,
    width: usize,
    q8: Option<[*mut c_void; 2]>,
}

impl PrefillScratch {
    // Index scoring can run before the next MoE batch reclaims the tail.
    // Its output size depends on context length as well as query count.
    pub(super) fn index_scratch_bytes(&self) -> usize {
        #[cfg(feature = "hip")]
        if self.loan_active {
            return self.contributions.bytes / self.tokens * self.loan_rows.unwrap();
        }
        self.contributions.bytes
    }

    fn work_buffers(&self, input: *const c_void) -> WorkBuffers {
        WorkBuffers {
            input,
            gate: self.gate.address,
            up: self.up.address,
            up_bytes: self.up.bytes,
            contributions: self.contributions.address,
            uses: self.slots.address,
            dim: self.dim,
            width: self.width,
            q8: self
                .q8
                .as_ref()
                .map(|q8| [q8.input.address, q8.hidden.address]),
        }
    }

    pub(super) fn mix_scratch(&self) -> &Buffer {
        &self.output
    }

    pub(super) fn profile_capacity(&self) -> usize {
        // At most four launches per expert, plus Q8 packing of input and hidden rows.
        self.tokens * self.routes * (4 + usize::from(self.q8.is_some())) + 2
    }
}

enum Reduction<'a> {
    Sum(Option<&'a [f32]>),
    Residual(usize),
}

pub(crate) enum SharedExpertEdit<'a> {
    Host(&'a dyn Fn(&mut [f32])),
    Device(f32),
}

impl PackedMatvec {
    // Single request only. The prefix holds all contribution slots for
    // short batches, including the shared expert. Long prompts take back
    // the tail before even the early shared projection can write to it.
    #[cfg(feature = "hip")]
    fn resize_loan(&mut self, rows: usize) -> io::Result<()> {
        let (Some(b), Some(cache)) = (&mut self.prefill, &mut self.routed) else {
            return Ok(());
        };
        let Some(limit) = b.loan_rows else {
            return Ok(());
        };
        let lend = rows <= limit;
        if lend == b.loan_active {
            return Ok(());
        }
        check("prefill loan ownership fence", unsafe {
            ds_gpu_loan_fence()
        })?;
        if lend {
            let offset = b.contributions.bytes / b.tokens * limit;
            let bytes = cache.lend(b.contributions.at(offset), b.contributions.bytes - offset);
            if bytes == 0 {
                b.loan_rows = None;
                return Ok(());
            }
        } else {
            cache.reclaim();
        }
        b.loan_active = lend;
        Ok(())
    }

    pub(crate) fn reserve_prefill(
        &mut self,
        tokens: usize,
        dim: usize,
        q8: bool,
    ) -> io::Result<()> {
        #[cfg(feature = "hip")]
        self.resize_loan(usize::MAX)?;
        if tokens == 1 && !q8 {
            self.prefill = None;
            return Ok(());
        }
        let Some(expert) = &self.expert else {
            return Ok(());
        };
        let width = expert.width;
        let routes = expert.group_size;
        let token_values = tokens * dim * size_of::<f32>();
        let hidden = tokens * width * size_of::<f32>();
        self.prefill = Some(PrefillScratch {
            #[cfg(feature = "hip")]
            loan_rows: (tokens > 512 && std::env::var("HAYASE_PREFILL_LOAN").as_deref() != Ok("0"))
                .then_some(512),
            #[cfg(feature = "hip")]
            loan_active: false,
            slots: Buffer::new(tokens * routes * size_of::<PrefillUse>())?,
            scales: Buffer::new(tokens * routes * size_of::<f32>())?,
            input: Buffer::new(token_values)?,
            #[cfg(feature = "hip")]
            worker: if q8 && tokens >= 2 {
                shared::Worker::new(width).ok()
            } else {
                None
            },
            gate: Buffer::new(hidden)?,
            up: Buffer::new(hidden)?,
            contributions: Buffer::new(token_values * routes)?,
            output: Buffer::new(token_values)?,
            tokens,
            chunk: tokens,
            dim,
            width,
            routes,
            q8: q8
                .then(|| ExpertQ8Scratch::reserve(tokens, dim, width))
                .transpose()?,
        });
        if self.profile.is_some() {
            self.enable_profile()?;
        }
        Ok(())
    }

    pub(crate) fn reserve_expert_q8(&mut self, dim: usize) -> io::Result<()> {
        let Some(batch) = &mut self.prefill else {
            return self.reserve_prefill(1, dim, true);
        };
        if batch.q8.is_none() {
            batch.q8 = Some(ExpertQ8Scratch::reserve(
                batch.tokens,
                batch.dim,
                batch.width,
            )?);
            if self.profile.is_some() {
                self.enable_profile()?;
            }
        }
        Ok(())
    }

    pub(crate) fn expert_q8_bytes(&self) -> usize {
        self.prefill
            .as_ref()
            .and_then(|batch| batch.q8.as_ref())
            .map_or(0, ExpertQ8Scratch::bytes)
    }

    pub(crate) fn route_prefill_window<const EXPERTS: usize, const TOP: usize>(
        &mut self,
        model: &Gguf,
        gate: (&str, usize),
        input: &[f32],
        logits: &mut [[f32; EXPERTS]],
        choices: &mut [[super::RouterChoice; TOP]],
    ) -> io::Result<bool> {
        let Some(batch) = &self.prefill else {
            return Ok(false);
        };
        let dim = batch.dim;
        let rows = choices.len();
        if rows > batch.tokens || input.len() != dim * rows || logits.len() != rows {
            return Err(io::Error::other("invalid prefill router batch"));
        }
        let ptr = batch.input.address;
        self.upload_activation(ptr, input)?;
        // Bound the logit workspace independently of the expert batch size.
        for (i, (scores, selected)) in logits
            .chunks_mut(128)
            .zip(choices.chunks_mut(128))
            .enumerate()
        {
            let src = ptr.wrapping_byte_add(i * 128 * dim * size_of::<f32>());
            if selected.len() < 2
                || !self.route_window(model, gate, (src, dim), scores, selected)?
            {
                return Ok(false);
            }
        }
        Ok(true)
    }

    pub(crate) fn set_prompt_chunk(&mut self, chunk: usize) {
        if let Some(batch) = &mut self.prefill {
            debug_assert_eq!(batch.tokens, 2 * chunk);
            batch.chunk = chunk;
        }
    }

    pub(crate) fn prefill_capacity(&self) -> usize {
        self.prefill.as_ref().map_or(0, |batch| batch.tokens)
    }

    pub(crate) fn prefill_bytes(&self) -> usize {
        self.prefill.as_ref().map_or(0, |batch| {
            #[cfg(feature = "hip")]
            let side = batch.worker.as_ref().map_or(0, shared::Worker::bytes);
            #[cfg(feature = "cuda")]
            let side = 0;
            side + batch.slots.bytes
                + batch.scales.bytes
                + batch.input.bytes
                + batch.gate.bytes
                + batch.up.bytes
                + batch.contributions.bytes
                + batch.output.bytes
                + batch.q8.as_ref().map_or(0, ExpertQ8Scratch::bytes)
        })
    }

    pub(crate) fn has_cached_expert(&self, route: (usize, usize)) -> bool {
        self.routed
            .as_ref()
            .is_some_and(|r| r.is_resident(route.0, route.1))
            || self
                .host_experts
                .as_ref()
                .is_some_and(|h| h.contains(route))
    }

    pub(crate) fn enable_recent_expert_windows(&mut self) {
        if let Some(cache) = &mut self.routed {
            cache.enable_recent_windows();
        }
    }

    pub(crate) fn sum_prefill_experts(
        &mut self,
        model: &Gguf,
        inputs: ExpertInputs<'_>,
        uses: &[PrefillUse],
        experts: &[PrefillExpert<'_>],
        edit_shared: Option<SharedExpertEdit<'_>>,
        output_scales: Option<&[f32]>,
    ) -> io::Result<Vec<f32>> {
        let count = self.enqueue_prefill_experts(
            model,
            inputs,
            uses,
            experts,
            edit_shared,
            Reduction::Sum(output_scales),
        )?;
        let out = self
            .prefill
            .as_ref()
            .expect("checked prefill scratch")
            .output
            .address;
        let mut result = vec![0.0f32; count];
        self.download_bytes(
            out,
            result.as_mut_ptr().cast(),
            size_of_val(result.as_slice()),
        )?;
        Ok(result)
    }

    pub(crate) fn sum_residual_experts(
        &mut self,
        model: &Gguf,
        inputs: ExpertInputs<'_>,
        part: usize,
        uses: &[PrefillUse],
        experts: &[PrefillExpert<'_>],
        shared_strength: f32,
    ) -> io::Result<()> {
        if !matches!(
            inputs,
            ExpertInputs::Residual { .. } | ExpertInputs::SharedReady(_)
        ) {
            return Err(io::Error::other("expected residual inputs"));
        }
        self.enqueue_prefill_experts(
            model,
            inputs,
            uses,
            experts,
            Some(SharedExpertEdit::Device(shared_strength)),
            Reduction::Residual(part),
        )?;
        Ok(())
    }

    fn enqueue_prefill_experts(
        &mut self,
        model: &Gguf,
        inputs: ExpertInputs<'_>,
        uses: &[PrefillUse],
        experts: &[PrefillExpert<'_>],
        edit_shared: Option<SharedExpertEdit<'_>>,
        reduction: Reduction<'_>,
    ) -> io::Result<usize> {
        let result = self.run_prefill_groups(model, inputs, uses, experts, edit_shared, reduction);
        // A failed layer must not leave requests queued for the next prompt.
        while self
            .prefetch
            .as_ref()
            .and_then(|p| p.next_route())
            .is_some()
        {
            let _ = self.finish_expert_read();
        }
        #[cfg(feature = "cuda")]
        if let Some(reader) = &mut self.direct {
            reader.drain();
        }
        result
    }

    fn run_prefill_groups(
        &mut self,
        model: &Gguf,
        inputs: ExpertInputs<'_>,
        uses: &[PrefillUse],
        experts: &[PrefillExpert<'_>],
        edit_shared: Option<SharedExpertEdit<'_>>,
        reduction: Reduction<'_>,
    ) -> io::Result<usize> {
        let batch = self
            .prefill
            .as_ref()
            .ok_or_else(|| io::Error::other("prefill scratch is not reserved"))?;
        let (input, n) = match inputs {
            ExpertInputs::Host(values) if values.len().is_multiple_of(batch.dim) => {
                (batch.input.address, values.len() / batch.dim)
            }
            ExpertInputs::PrefillRouted(rows) => (batch.input.address, rows),
            ExpertInputs::Routed(rows) => {
                self.input
                    .require("routed expert input", rows * batch.dim * size_of::<f32>())?;
                (self.input.address, rows)
            }
            ExpertInputs::SharedReady(rows) => (self.residual_hidden(0), rows),
            ExpertInputs::Residual { rows, .. }
                if rows != 0
                    && rows <= self.residual_rows()
                    && self.residual_width() == batch.dim =>
            {
                (self.residual_hidden(0), rows)
            }
            ExpertInputs::Residual { .. } => {
                return Err(io::Error::other("invalid residual MoE batch"));
            }
            ExpertInputs::Host(_) => {
                return Err(io::Error::other("invalid prefill MoE input width"));
            }
        };
        let routes = uses.len().checked_div(n).unwrap_or(0);
        if n == 0
            || n > batch.tokens
            || routes == 0
            || routes > batch.routes
            || uses.len() != n * routes
            || experts.first().is_none_or(|e| e.expert.routed.is_some())
        {
            return Err(io::Error::other("invalid prefill MoE batch"));
        }
        #[cfg(feature = "hip")]
        self.resize_loan(n)?;
        #[cfg(feature = "hip")]
        let batch = self.prefill.as_ref().unwrap();
        let buffers = batch.work_buffers(input);
        let chunk = batch.chunk;
        let dim = batch.dim;
        // Pruning preserves slot numbers and the original router summation order.
        // The padded tail of uses is not live. Only ranges in the plan count.
        let sparse = experts.iter().map(|work| work.uses.len()).sum::<usize>() < uses.len();
        let output_scales = match reduction {
            Reduction::Sum(scales) => scales,
            Reduction::Residual(_) => None,
        };
        #[cfg(feature = "hip")]
        let masked = matches!(reduction, Reduction::Residual(_)) && n <= 8 && uses.len() <= 64;
        #[cfg(feature = "cuda")]
        let masked = sparse && uses.len() <= 64 && output_scales.is_none();
        let active = if masked {
            experts
                .iter()
                .flat_map(|work| &uses[work.uses.clone()])
                .fold(0u64, |mask, u| mask | (1u64 << u.slot))
        } else {
            0
        };
        if sparse && !masked && !matches!(inputs, ExpertInputs::SharedReady(_)) {
            let bytes = uses.len() * dim * size_of::<f32>();
            batch
                .contributions
                .require("sparse expert contributions", bytes)?;
            check("clear sparse expert contributions", unsafe {
                ds_gpu_zero(buffers.contributions, bytes)
            })?;
        }
        let out = batch.output.address;
        let scales = batch.scales.address;
        let scales = if let Some(values) = output_scales {
            if values.len() != uses.len() {
                return Err(io::Error::other("invalid prefill expert output scales"));
            }
            self.upload_activation(scales, values)?;
            scales.cast_const()
        } else {
            std::ptr::null()
        };
        let verification = matches!(
            inputs,
            ExpertInputs::Residual {
                verification: true,
                ..
            }
        );
        let mut cpu = None;
        let mut filtered;
        let mut experts = experts;
        if self.cpu_expert
            && matches!(
                inputs,
                ExpertInputs::Residual {
                    rows: 1,
                    verification: false
                }
            )
            && dim.is_multiple_of(256)
            && buffers.width.is_multiple_of(256)
            && let Some(host) = &self.host_experts
        {
            for (i, work) in experts.iter().enumerate().skip(1) {
                let Some(route) = work.expert.routed else {
                    continue;
                };
                if self.cached_route(route.0, route.1)
                    || !host.contains(route)
                    || work.uses.len() != 1
                {
                    continue;
                }
                let mut kinds = [TensorType::F32; 3];
                let mut sizes = [0; 3];
                for (j, (name, _)) in work.expert.sources.iter().enumerate() {
                    let t = model.tensor(name)?;
                    kinds[j] = t.kind;
                    sizes[j] = if j == 2 {
                        matrix_bytes(t, buffers.width, dim)?
                    } else {
                        matrix_bytes(t, dim, buffers.width)?
                    };
                }
                if !kinds.iter().copied().all(super::cpu_expert::supported) {
                    continue;
                }
                let Some(matrices) = host.copy_matrices(route, sizes) else {
                    continue;
                };
                let usage = *uses
                    .get(work.uses.start)
                    .ok_or_else(|| io::Error::other("invalid CPU expert use"))?;
                if usage.slot as usize >= routes || usage.token != 0 {
                    return Err(io::Error::other("invalid CPU slot"));
                }
                let mut x = vec![0.; dim];
                self.download_bytes(input, x.as_mut_ptr().cast(), dim * 4)?;
                let (tx, rx) = std::sync::mpsc::channel();
                rayon::spawn(move || {
                    let _ = tx.send(super::cpu_expert::compute(kinds, matrices, x, usage.scale));
                });
                cpu = Some((usage.slot as usize, rx));
                filtered = experts.to_vec();
                filtered.remove(i);
                experts = &filtered;
                break;
            }
        }
        // Each expert writes its own slots. Execution order can change while
        // the final sum still follows each token's router order.
        let recent = self
            .routed
            .as_mut()
            .is_some_and(|cache| cache.observe_routes(experts, uses, n));
        // A single residual token can submit the RAM copies before shared
        // work. Keep the final reduction in the original router slot order.
        let batch_q8 = buffers.q8.is_some() && self.resident_expert_batch_bytes() != 0;
        let overlap = cfg!(feature = "hip")
            && batch_q8
            && matches!(
                inputs,
                ExpertInputs::Residual {
                    rows: 1,
                    verification: false
                }
            )
            && self.pipeline.as_ref().is_some_and(|p| p.has_copy_stream())
            && self.host_experts.is_some();
        let order = if overlap || recent || self.resident_experts_first_bytes() != 0 {
            self.prefill_resident_first(experts, verification || overlap)
        } else {
            None
        };
        let group_at = |i| order.as_ref().map_or(i, |order| order[i]);
        // Walk the same order for refills. By the time a slot frees up, an
        // already processed resident expert may have been evicted.
        // Prefetch only for prompts. Keep fixed buffers available for decode
        // and draft verification, where there is little work to hide a read.
        #[cfg(feature = "cuda")]
        let mut direct_plan = if n > 1
            && !verification
            && self.direct.as_ref().is_some_and(|d| d.can_prefetch())
            && self.parallel_weight_reads
            && self.host_experts.is_none()
        {
            let mut plan = (0..experts.len()).map(|i| &experts[group_at(i)].expert);
            self.start_direct_reads(model, &mut plan)?;
            Some(plan)
        } else {
            None
        };
        // Queue only disk misses, in the same order as the GPU submissions.
        // Resident batches and host hits don't consume queue slots.
        let mut misses = Vec::new();
        if cfg!(feature = "hip")
            && self
                .prefetch
                .as_ref()
                .is_some_and(|p| n >= 32 || p.io_uring)
        {
            for i in 0..experts.len() {
                let e = &experts[group_at(i)].expert;
                if e.routed
                    .is_some_and(|route| !self.has_cached_expert(route) && !self.tiered(route))
                {
                    misses.push(Expert {
                        sources: e.sources,
                        routed: e.routed,
                        scale: e.scale,
                    });
                }
            }
        }
        if let Some(reader) = self.prefetch.as_mut() {
            let drop_count = reader.predictions_to_drop(&misses);
            for _ in 0..drop_count {
                self.finish_expert_read()?;
            }
        }
        let mut remaining_misses = misses.as_slice();
        let streaming = n >= 2048;
        #[cfg(feature = "hip")]
        let streaming = streaming
            || (self.direct_shards.is_some() && n >= super::prefetch::DIRECT_PREFILL_ROWS);
        // Let the first SSD reads overlap the synchronous routing upload
        // and input packing. Only cache misses enter the reader, in demand order.
        if !remaining_misses.is_empty() {
            self.start_expert_read(model, (remaining_misses, 0), streaming)?;
        }
        if let ExpertInputs::Host(values) = inputs {
            self.upload_activation(input, values)?;
        }
        let ready = matches!(inputs, ExpertInputs::SharedReady(_));
        let mut next = if ready {
            self.upload_values(
                buffers
                    .uses
                    .cast_mut()
                    .wrapping_byte_add(n * size_of::<PrefillUse>()),
                &uses[n..],
            )?;
            1
        } else {
            self.upload_expert_routes(&buffers, uses, n)?;
            0
        };
        #[cfg(feature = "hip")]
        let pending = if verification
            && next == 0
            && experts[0].uses == (0..n)
            && matches!(&edit_shared, Some(SharedExpertEdit::Device(s)) if *s==0.)
        {
            let pending = self.start_shared_window(model, &experts[0].expert, buffers, n)?;
            if pending.is_some() {
                next = 1;
            }
            pending
        } else {
            None
        };
        while next < experts.len() {
            #[cfg(feature = "cuda")]
            if let Some(plan) = &mut direct_plan
                && plan.len() != 0
            {
                self.start_direct_reads(model, plan)?;
            }
            if !remaining_misses.is_empty()
                && self
                    .prefetch
                    .as_ref()
                    .is_some_and(|p| !p.queue_full(streaming))
            {
                // A wide pass can scan more weights than fit alongside the
                // registered host cache. Keep short follow-ups cacheable.
                self.start_expert_read(model, (remaining_misses, 0), streaming)?;
            }
            if next == 0
                && overlap
                && experts[0].uses == (0..1)
                && let Some(SharedExpertEdit::Device(strength)) = &edit_shared
            {
                let remaining = (1..experts.len()).map(|i| &experts[group_at(i)]);
                let processed = self.run_resident_q8_batch(
                    model,
                    buffers,
                    uses,
                    remaining,
                    n,
                    Some((&experts[0].expert, *strength)),
                )?;
                if processed != 0 {
                    next += processed + 1;
                    continue;
                }
            }
            let group = group_at(next);
            if batch_q8 && group != 0 {
                let remaining = (next..experts.len()).map(|i| &experts[group_at(i)]);
                let processed =
                    self.run_resident_q8_batch(model, buffers, uses, remaining, n, None)?;
                if processed != 0 {
                    next += processed;
                    continue;
                }
            }
            next += 1;
            let work = &experts[group];
            let count = work.uses.len();
            if count == 0 || count > n || work.uses.end > uses.len() {
                return Err(io::Error::other("invalid prefill expert uses"));
            }
            let mass = if work.expert.routed.is_some_and(|r| self.tiered(r)) {
                uses[work.uses.clone()]
                    .iter()
                    .map(|u| u.scale.abs())
                    .sum::<f32>()
                    / n as f32
            } else {
                0.
            };
            // Keep the per-chunk kernel thresholds and rounding. Both
            // spans use the same weight claim and global token/slot IDs.
            let split = if n > chunk && group != 0 {
                uses[work.uses.clone()].partition_point(|u| (u.token as usize) < chunk)
            } else {
                count
            };
            let uses = buffers
                .uses
                .cast::<PrefillUse>()
                .wrapping_add(work.uses.start)
                .cast();
            if remaining_misses
                .first()
                .is_some_and(|e| e.routed == work.expert.routed)
            {
                remaining_misses = &remaining_misses[1..];
            }
            self.run_prefill_expert(
                model,
                &work.expert,
                WorkBuffers { uses, ..buffers },
                count,
                split,
                mass,
            )?;
            if group == 0 {
                match &edit_shared {
                    Some(SharedExpertEdit::Host(edit)) => {
                        let mut values = vec![0.0f32; dim];
                        let bytes = dim * size_of::<f32>();
                        for token in 0..n {
                            let ptr = buffers
                                .contributions
                                .cast::<f32>()
                                .wrapping_add(token * dim * routes)
                                .cast();
                            self.download_bytes(ptr, values.as_mut_ptr().cast(), bytes)?;
                            edit(&mut values);
                            self.upload_activation(ptr, &values)?;
                        }
                    }
                    Some(SharedExpertEdit::Device(strength)) => {
                        self.remove_residual_directions(
                            buffers.contributions,
                            n,
                            dim * routes,
                            *strength,
                        )?;
                    }
                    None => {}
                }
            }
        }
        #[cfg(feature = "hip")]
        if let Some(pending) = pending {
            pending.join()?;
        }
        if let Some((slot, rx)) = cpu {
            let values = rx
                .recv()
                .map_err(|_| io::Error::other("CPU expert failed"))?;
            if values.len() != dim {
                return Err(io::Error::other("invalid CPU output"));
            }
            self.upload_activation(
                buffers.contributions.wrapping_byte_add(slot * dim * 4),
                &values,
            )?;
            self.cpu_routes += 1;
        }
        if let Some(profile) = &mut self.profile {
            profile.stats.prefill_expert_groups += experts.len() as u64;
            profile.stats.prefill_expert_uses += uses.len() as u64;
            let groups = &mut profile.stats.routed_groups_by_rows;
            for work in experts[1..].iter().filter(|work| !work.uses.is_empty()) {
                groups[work.uses.len().min(groups.len()) - 1] += 1;
            }
        }
        #[cfg(feature = "hip")]
        if masked && let Reduction::Residual(part) = reduction {
            self.expand_routes(part, buffers.contributions, n, routes, active)?;
            return Ok(n * dim);
        }
        self.launch("sum prefill expert contributions", |_| unsafe {
            #[cfg(feature = "cuda")]
            if masked {
                return ds_gpu_sum_short_routes(
                    out,
                    buffers.contributions,
                    dim as u32,
                    n as u32,
                    routes as u32,
                    active,
                );
            }
            ds_gpu_sum_prefill_experts(
                out,
                buffers.contributions,
                scales,
                dim as u32,
                n as u32,
                routes as u32,
            )
        })?;
        if let Reduction::Residual(part) = reduction {
            self.expand_residual(0, n, part, out)?;
        }
        Ok(n * dim)
    }

    fn run_resident_q8_batch<'a>(
        &mut self,
        model: &Gguf,
        buffers: WorkBuffers,
        uses: &[PrefillUse],
        mut remaining: impl Iterator<Item = &'a PrefillExpert<'a>>,
        input_tokens: usize,
        shared: Option<(&Expert<'_>, f32)>,
    ) -> io::Result<usize> {
        let (Some([input_q8, _]), Some(cache), Some(batch), Some(first)) = (
            buffers.q8,
            self.routed.as_ref(),
            self.expert
                .as_ref()
                .and_then(|expert| expert.resident_batch.as_ref()),
            remaining.next(),
        ) else {
            return Ok(0);
        };
        let WorkBuffers {
            dim,
            width,
            contributions,
            ..
        } = buffers;
        let (hidden, hidden_q8) = (batch.hidden.address, batch.outputs.address);
        // The FP32 partial-output buffer can hold the packed hidden rows.
        let capacity = batch.capacity.min(batch.outputs.bytes / (width / 32 * 36));
        let names = first.expert.sources.map(|source| source.0);
        let Some((layer, id)) = first.expert.routed else {
            return Ok(0);
        };
        let mixed = shared.is_some();
        let loading = !cache.is_resident(layer, id);
        // Long prompt groups benefit from the dedicated multi-row kernels.
        let capacity = if input_tokens <= 6 && (!loading || cfg!(feature = "hip")) {
            capacity
        } else {
            capacity.min(MAX_EXPERT_BATCH)
        };
        let group_limit = if loading && !mixed {
            #[cfg(feature = "hip")]
            let slots = if self.host_experts.is_some() {
                capacity.min(MAX_EXPERT_BATCH)
            } else {
                0
            };
            #[cfg(feature = "cuda")]
            let slots = self.direct.as_ref().map_or(0, |reader| reader.capacity());
            capacity.min(cache.claimable_slots(layer)).min(slots)
        } else {
            capacity
        };
        if group_limit < 2 {
            return Ok(0);
        }
        let mut groups = [first; MAX_Q8_BATCH];
        let (mut count, mut tokens) = (0, 0);
        for work in std::iter::once(first).chain(remaining.take(group_limit - 1)) {
            if work.uses.is_empty()
                || work.uses.len() > input_tokens
                || work.uses.end > uses.len()
                || tokens + work.uses.len() > capacity
                || work.expert.sources.map(|source| source.0) != names
                || !work
                    .expert
                    .routed
                    .is_some_and(|route @ (candidate_layer, id)| {
                        if layer != candidate_layer {
                            return false;
                        }
                        let resident = cache.is_resident(layer, id);
                        if mixed && resident {
                            return true;
                        }
                        if mixed || loading {
                            let host_hit = self
                                .host_experts
                                .as_ref()
                                .is_some_and(|host| host.contains(route));
                            // HIP batches transfers from pinned host memory.
                            // CUDA batches SSD reads only for host misses.
                            !resident && host_hit == cfg!(feature = "hip") && !self.tiered(route)
                        } else {
                            resident
                        }
                    })
            {
                break;
            }
            groups[count] = work;
            count += 1;
            tokens += work.uses.len();
        }
        // Submit the first ready group while the copy stream fills the next
        // slots. Avoid a single-expert tail that cannot use the batch kernels.
        #[cfg(feature = "hip")]
        if loading
            && !mixed
            && input_tokens <= 4
            && count >= 5
            && self.pipeline.as_ref().is_some_and(|p| p.has_copy_stream())
        {
            count -= 2;
        }
        if count < 2 {
            return Ok(0);
        }
        let [gate, up, down] = [
            model.tensor(names[0])?,
            model.tensor(names[1])?,
            model.tensor(names[2])?,
        ];
        if gate.kind != up.kind || !supports_q8_expert(gate.kind) || !supports_q8_expert(down.kind)
        {
            return Ok(0);
        }
        let expected = [
            matrix_bytes(gate, dim, width)?,
            matrix_bytes(up, dim, width)?,
            matrix_bytes(down, width, dim)?,
        ];
        let mut pairs = [Q8ExpertPair {
            weights: [std::ptr::null(); 3],
            uses: [uses[0]; 2],
            hidden_slot: 0,
            count: 0,
        }; MAX_Q8_BATCH];
        let (mut pair_count, mut hidden_slot) = (0, 0);
        let mut outstanding = [None; MAX_Q8_BATCH];
        let mut protected = [None; MAX_Q8_BATCH];
        let mut uploads = 0;
        let mut submitted = 0;
        let result = (|| {
            for (index, work) in groups[..count].iter().enumerate() {
                let (layer, expert) = work.expert.routed.expect("checked expert route");
                let Some(claim) = self
                    .routed
                    .as_mut()
                    .and_then(|cache| cache.claim_excluding(layer, expert, &protected[..index]))
                else {
                    if mixed || loading {
                        break;
                    }
                    return Err(io::Error::other("Q8 expert has no cache slot"));
                };
                #[cfg(feature = "cuda")]
                let claim = claim.expand(index)?;
                protected[index] = Some(claim);
                if !claim.hit {
                    outstanding[uploads] = Some(claim);
                    uploads += 1;
                }
                if (!mixed && claim.hit == loading) || claim.sizes != expected {
                    return Err(io::Error::other(
                        "Q8 expert no longer matches its cache slot",
                    ));
                }
                self.record_expert_claim(claim);
                if !claim.hit {
                    // Keep the usual cache order. If the next claim would reuse one of
                    // these slots, enqueue this batch before another upload can use it.
                    self.routed
                        .as_mut()
                        .expect("checked expert cache")
                        .complete(claim, true);
                }
                submitted += 1;
                let weights = claim.addresses.map(|address| address.cast_const());
                for pair in uses[work.uses.clone()].chunks(2) {
                    pairs[pair_count] = Q8ExpertPair {
                        weights,
                        uses: [pair[0], *pair.last().expect("nonempty token pair")],
                        hidden_slot,
                        count: pair.len() as u32,
                    };
                    pair_count += 1;
                    hidden_slot += pair.len() as u32;
                }
            }
            if submitted == 0 {
                return Ok(());
            }
            #[cfg(feature = "hip")]
            let split = mixed && outstanding[..uploads].iter().flatten().any(|c| c.copy_safe);
            #[cfg(feature = "hip")]
            if uploads != 0 {
                self.upload_host_prefill_batch(&outstanding[..uploads], split)?;
            }
            #[cfg(feature = "cuda")]
            if loading {
                self.upload_direct_experts(
                    model,
                    (0..submitted).map(|i| {
                        (
                            &groups[i].expert,
                            outstanding[i].expect("claimed direct upload"),
                        )
                    }),
                )?;
            }
            let gate_result = (|| {
                #[cfg(feature = "hip")]
                if let Some((expert, strength)) = shared {
                    self.run_prefill_expert(model, expert, buffers, 1, 1, 1.)?;
                    self.remove_residual_directions(contributions, 1, dim * uses.len(), strength)?;
                    if split {
                        self.host_experts
                            .as_ref()
                            .expect("host cache")
                            .wait_host_batch(0)?;
                        if let Some(p) = &mut self.profile {
                            p.split_gate = Some(p.pending);
                        }
                    }
                }
                self.launch("apply batched resident Q8 gate and up", |gpu| unsafe {
                    ds_gpu_batched_expert_q8(
                        gate.kind as u32,
                        pairs.as_ptr(),
                        pair_count as u32,
                        input_q8,
                        hidden,
                        width as u32,
                        dim as u32,
                        false,
                        gpu.wide_iq_gate,
                    )
                })?;
                self.pack_expert_q8(hidden, hidden_q8, width, hidden_slot)
            })();
            // Fence the down matrices even on shared/gate failures before
            // any claim can be invalidated or its slot reused.
            #[cfg(feature = "hip")]
            if split {
                self.host_experts
                    .as_ref()
                    .expect("host cache")
                    .wait_host_batch(1)?;
                if let Some(p) = &mut self.profile {
                    p.stats.split_down_batches += 1;
                    p.stats.split_down_bytes += outstanding[..uploads]
                        .iter()
                        .flatten()
                        .filter(|c| c.copy_safe)
                        .map(|c| c.sizes[2])
                        .sum::<usize>();
                }
            }
            gate_result?;
            self.launch("apply batched resident Q8 down", |gpu| unsafe {
                ds_gpu_batched_expert_q8(
                    down.kind as u32,
                    pairs.as_ptr(),
                    pair_count as u32,
                    hidden_q8,
                    contributions,
                    dim as u32,
                    width as u32,
                    true,
                    gpu.wide_iq_gate,
                )
            })
        })();
        if result.is_err()
            && let Some(cache) = &mut self.routed
        {
            for claim in outstanding.into_iter().flatten() {
                cache.invalidate(claim);
            }
        }
        result?;
        if submitted == 0 {
            return Ok(0);
        }
        self.record_q8_expert_products(3 * u64::from(hidden_slot));
        if let Some(profile) = &mut self.profile {
            profile.stats.fused_expert_gate_up_calls += 1;
            profile.stats.resident_expert_batches += 1;
            if uploads > 1 {
                profile.stats.uploaded_experts_batched += uploads as u64;
            }
            profile.stats.resident_experts_batched += (submitted - uploads) as u64;
        }
        Ok(submitted)
    }

    #[cfg(feature = "hip")]
    fn upload_host_prefill_batch(
        &mut self,
        claims: &[Option<Claim>],
        defer_wait: bool,
    ) -> io::Result<()> {
        let host = self.host_experts.as_ref().expect("checked host cache");
        let stream = self
            .pipeline
            .as_ref()
            .and_then(super::pipeline::Pipeline::copy_stream);
        let started = self.profile.is_some().then(Instant::now);
        host.upload_host_batch(claims, stream, defer_wait)?;
        if let (Some(profile), Some(started)) = (&mut self.profile, started) {
            profile.stats.async_weight_enqueue_ns += elapsed_ns(started);
            for claim in claims.iter().flatten() {
                Self::record_host_expert_upload(
                    &mut profile.stats,
                    *claim,
                    stream.is_some() && claim.copy_safe,
                );
            }
        }
        Ok(())
    }

    fn prefill_resident_first(
        &mut self,
        experts: &[PrefillExpert<'_>],
        verification: bool,
    ) -> Option<Vec<usize>> {
        let cache = self.routed.as_ref()?;
        let host_batches = self.host_experts.as_ref().filter(|_| {
            cfg!(feature = "hip") && verification && self.resident_expert_batch_bytes() != 0
        });
        let mut order = (0..experts.len()).collect::<Vec<_>>();
        // Keep the shared expert first and each group's order stable. Grouping
        // host weights removes disk misses from a contiguous DMA batch.
        order.sort_by_key(|&index| {
            let Some(route @ (layer, id)) = experts[index].expert.routed else {
                return 0;
            };
            if cache.is_resident(layer, id) {
                return 0;
            }
            1 + u8::from(host_batches.is_some_and(|host| !host.contains(route)))
        });
        if order.windows(2).any(|pair| pair[0] > pair[1])
            && let Some(profile) = &mut self.profile
        {
            profile.stats.prefill_resident_first_groups += 1;
        }
        Some(order)
    }

    fn run_prefill_expert(
        &mut self,
        model: &Gguf,
        expert: &Expert<'_>,
        buffers: WorkBuffers,
        count: usize,
        split: usize,
        mass: f32,
    ) -> io::Result<()> {
        let ready = if expert.routed.is_some()
            && self
                .prefetch
                .as_ref()
                .and_then(|reader| reader.next_route())
                == expert.routed
        {
            self.finish_expert_read()?
        } else {
            None
        };
        let claim = expert
            .routed
            .and_then(|(layer, id)| self.routed.as_mut()?.claim(layer, id));
        #[cfg(feature = "cuda")]
        let claim = claim.map(|c| c.expand(0)).transpose()?;
        if let Some(claim) = claim {
            self.record_expert_claim(claim);
        }
        let mut retain = true;
        let result = (|| {
            let mut available = claim;
            if let Some(slot) = available.as_mut()
                && !slot.hit
                && self.tiered(slot.route())
            {
                retain = self.iq_tier.as_mut().unwrap().upload(*slot, mass)?;
                slot.hit = true;
            }
            if let (Some(ready), Some(slot)) = (ready, available.as_mut())
                && !slot.hit
                && slot.route() == ready.route
                && slot.sizes == ready.sizes
            {
                let upload = self.upload_prefetched_expert(ready, *slot)?;
                #[cfg(feature = "hip")]
                if upload.separate && split == count && count <= 6 && buffers.q8.is_some() {
                    slot.hit = true;
                    return self.run_prefill_matrices(
                        model,
                        expert.sources,
                        available,
                        buffers,
                        count,
                        Some(upload),
                    );
                }
                // The copy stream records the last event after all three
                // matrices. One dependency suffices before the fused gate.
                self.prefetch
                    .as_ref()
                    .expect("active reader")
                    .wait_part(upload, 2)?;
                slot.hit = true;
            }
            if let (Some(route), Some(slot)) = (expert.routed, available.as_mut())
                && buffers.q8.is_some()
                && !slot.hit
                && self.upload_host_expert(route, *slot)?
            {
                // The matrices are ready on the compute stream. Complete the
                // original cache claim after their kernels have been enqueued.
                slot.hit = true;
            }
            #[cfg(feature = "cuda")]
            if let Some(slot) = available.as_mut()
                && !slot.hit
                && self.direct.is_some()
            {
                self.upload_direct_experts(model, std::iter::once((expert, *slot)))?;
                slot.hit = true;
            }
            #[cfg(feature = "hip")]
            if count >= 16
                && self.gemm.is_some()
                && buffers.q8.is_some()
                && let Some(slot) = available.filter(|s| s.hit)
            {
                return self.tuned_expert(model, expert, slot, buffers, count);
            }
            if split != 0 && split < count {
                self.run_prefill_matrices(model, expert.sources, available, buffers, split, None)?;
                if let Some(slot) = &mut available {
                    slot.hit = true;
                }
                let uses = buffers.uses.cast::<PrefillUse>().wrapping_add(split).cast();
                self.run_prefill_matrices(
                    model,
                    expert.sources,
                    available,
                    WorkBuffers { uses, ..buffers },
                    count - split,
                    None,
                )
            } else {
                self.run_prefill_matrices(model, expert.sources, available, buffers, count, None)
            }
        })();
        if let (Some(claim), Some(cache)) = (claim, &mut self.routed) {
            // A base-only claim is transient. Never advertise a reduced
            // precision matrix as a full cache hit in a subsequent window.
            cache.complete(claim, retain && result.is_ok());
        }
        result
    }

    fn shared_k_wmma(&self, b: WorkBuffers, count: u32) -> bool {
        cfg!(feature = "hip")
            && self.wmma_experts
            && !self.legacy_expert_q8
            && b.q8.is_some()
            && count.is_multiple_of(64)
            && b.dim.is_multiple_of(256)
            && b.width.is_multiple_of(256)
    }

    fn run_prefill_matrices(
        &mut self,
        model: &Gguf,
        sources: [(&str, u64); 3],
        claim: Option<Claim>,
        buffers: WorkBuffers,
        count: usize,
        pending: Option<super::PrefetchedUpload>,
    ) -> io::Result<()> {
        let WorkBuffers {
            input,
            gate,
            up,
            up_bytes,
            contributions,
            uses,
            dim,
            width,
            q8,
        } = buffers;
        let count = count as u32;
        #[cfg(feature = "cuda")]
        if self.try_expert_graph(model, sources, claim, buffers, count)? {
            return Ok(());
        }
        // A cold expert can start its fused gate as soon as gate/up arrive.
        // Fence down even on gate failure before the slot can be reused.
        let gate_result = (|| {
            if let Some(upload) = pending {
                self.prefetch
                    .as_ref()
                    .expect("active reader")
                    .wait_part(upload, 1)?;
            }
            self.run_prefill_gate_up(model, [sources[0], sources[1]], claim, buffers, count)
        })();
        if let Some(upload) = pending {
            self.prefetch
                .as_ref()
                .expect("active reader")
                .wait_part(upload, 2)?;
        }
        let fused = gate_result?;
        let geometry = [(dim, width), (dim, width), (width, dim)];
        let addresses = [
            (input, gate),
            (input, up),
            (gate.cast_const(), contributions),
        ];
        for (part, ((source, (columns, rows)), (input, output))) in sources
            .into_iter()
            .zip(geometry)
            .zip(addresses)
            .enumerate()
            .skip(if fused { 2 } else { 0 })
        {
            let cached = claim.map(|claim| (claim, part));
            let weights = self.expert_matrix(model, source, (columns, rows), cached, None)?;
            let kind = model.tensor(source.0)?.kind;
            let down = part == 2;
            if let Some([input_q8, hidden_q8]) = q8
                && (supports_q8_expert(kind)
                    || (claim.is_none()
                        && matches!(kind, TensorType::Q5K | TensorType::Q6K)
                        && self.shared_k_wmma(buffers, count)))
            {
                #[cfg(feature = "hip")]
                if down
                    && self.wmma_experts
                    && !self.legacy_expert_q8
                    && count > 128
                    && matches!(kind as u32, 17 | 22)
                    && self.fuse_down
                {
                    let mut used = false;
                    self.launch("apply expert weights to Q8 activations", |_| unsafe {
                        ds_gpu_try_ordered_down(
                            kind as u32,
                            weights,
                            input,
                            output,
                            uses,
                            rows as u32,
                            columns as u32,
                            count,
                            up,
                            up_bytes,
                            &mut used,
                        )
                    })?;
                    if used {
                        if let Some(profile) = &mut self.profile {
                            profile.stats.expert_q8_1_blocks +=
                                (columns / 32) as u64 * u64::from(count);
                        }
                        self.record_q8_expert_products(u64::from(count));
                        continue;
                    }
                }
                if down {
                    self.pack_expert_q8(input, hidden_q8, columns, count)?;
                }
                self.launch("apply expert weights to Q8 activations", |gpu| unsafe {
                    ds_gpu_prefill_expert_q8(
                        kind as u32,
                        weights,
                        std::ptr::null(),
                        if down { hidden_q8 } else { input_q8 },
                        output,
                        uses,
                        rows as u32,
                        columns as u32,
                        count,
                        down,
                        if down { up } else { std::ptr::null_mut() },
                        up_bytes,
                        gpu.wmma_experts || gpu.k_tensor_prefill,
                        gpu.iq_reuse,
                        gpu.wide_iq_gate,
                    )
                })?;
                self.record_q8_expert_products(u64::from(count));
            } else {
                let wave32 = down && self.uses_wave32(kind, columns as u32, rows as u32);
                self.launch("apply expert weights to prefill tokens", |gpu| unsafe {
                    ds_gpu_prefill_matvec(
                        kind as u32,
                        weights,
                        input,
                        output,
                        uses,
                        rows as u32,
                        columns as u32,
                        count,
                        down,
                        wave32,
                        gpu.k_tensor_prefill,
                    )
                })?;
                if wave32 && let Some(profile) = &mut self.profile {
                    profile.stats.prefill_wave32_pairs += u64::from(count / 2);
                }
            }
            if part == 1 {
                self.launch("activate prefill expert rows", |_| unsafe {
                    ds_gpu_prefill_activation(gate, up, uses, width as u32, count)
                })?;
            }
        }
        Ok(())
    }

    fn run_prefill_gate_up(
        &mut self,
        model: &Gguf,
        [gate, up]: [(&str, u64); 2],
        claim: Option<Claim>,
        buffers: WorkBuffers,
        count: u32,
    ) -> io::Result<bool> {
        if !self.fused_expert_gate_up {
            return Ok(false);
        }
        let kind = model.tensor(gate.0)?.kind;
        if claim.is_none()
            && matches!(kind, TensorType::Q5K | TensorType::Q6K)
            && self.shared_k_wmma(buffers, count)
        {
            return Ok(false);
        }
        let input_q8 = buffers
            .q8
            .filter(|_| supports_q8_expert(kind))
            .map(|[input, _]| input);
        // A cache slot gives gate and up separate destinations even on a miss.
        if (claim.is_some_and(|claim| !claim.hit) && input_q8.is_none())
            || model.tensor(up.0)?.kind != kind
        {
            return Ok(false);
        }
        let geometry = (buffers.dim, buffers.width);
        if claim.is_none() {
            let Some(resident) = &self.resident else {
                return Ok(false);
            };
            for (name, row) in [gate, up] {
                if row != 0
                    || Self::resident_projection(resident, model, name, geometry.0, geometry.1)?
                        .is_none()
                {
                    return Ok(false);
                }
            }
        }
        let gate =
            self.expert_matrix(model, gate, geometry, claim.map(|claim| (claim, 0)), None)?;
        let up = self.expert_matrix(model, up, geometry, claim.map(|claim| (claim, 1)), None)?;
        if let Some(input_q8) = input_q8 {
            self.launch("apply fused gate and up to Q8 activations", |gpu| unsafe {
                ds_gpu_prefill_expert_q8(
                    kind as u32,
                    gate,
                    up,
                    input_q8,
                    buffers.gate,
                    buffers.uses,
                    buffers.width as u32,
                    buffers.dim as u32,
                    count,
                    false,
                    buffers.up,
                    buffers.up_bytes,
                    gpu.wmma_experts || gpu.k_tensor_prefill,
                    gpu.iq_reuse,
                    gpu.wide_iq_gate,
                )
            })?;
            self.record_q8_expert_products(2 * u64::from(count));
        } else {
            self.launch("apply fused gate and up to prefill tokens", |gpu| unsafe {
                ds_gpu_prefill_gate_up(
                    kind as u32,
                    gate,
                    up,
                    buffers.input,
                    buffers.gate,
                    buffers.uses,
                    buffers.width as u32,
                    buffers.dim as u32,
                    count,
                    gpu.k_tensor_prefill,
                )
            })?;
        }
        if let Some(profile) = &mut self.profile {
            profile.stats.fused_expert_gate_up_calls += 1;
        }
        Ok(true)
    }

    fn upload_expert_routes(
        &mut self,
        buffers: &WorkBuffers,
        uses: &[PrefillUse],
        n: usize,
    ) -> io::Result<()> {
        let dim = buffers.dim;
        // Pass small routing tables by value with the Q8 launch to avoid a
        // blocking copy between the router and the expert kernels.
        if let Some([packed, _]) = buffers
            .q8
            .filter(|_| !self.legacy_expert_q8 && uses.len() <= 42)
        {
            self.launch("quantize routed expert activations", |_| unsafe {
                ds_gpu_quantize_routed_q8_1(
                    buffers.input,
                    packed,
                    dim as u32,
                    n as u32,
                    buffers.uses.cast_mut(),
                    uses.as_ptr(),
                    uses.len() as u32,
                )
            })?;
            if let Some(profile) = &mut self.profile {
                profile.stats.expert_q8_1_blocks += (dim / 32 * n) as u64;
                profile.stats.activation_upload_bytes += size_of_val(uses);
            }
            return Ok(());
        }
        self.upload_values(buffers.uses.cast_mut(), uses)?;
        if let Some([input, _]) = buffers.q8 {
            // Send the routing table before scheduling quantization so its
            // synchronous upload does not stall the compute stream.
            self.pack_expert_q8(buffers.input, input, dim, n as u32)?;
        }

        Ok(())
    }

    fn pack_expert_q8(
        &mut self,
        input: *const c_void,
        output: *mut c_void,
        columns: usize,
        tokens: u32,
    ) -> io::Result<()> {
        let legacy = self.legacy_expert_q8;
        let quantize = if legacy {
            ds_gpu_quantize_expert_q8
        } else {
            ds_gpu_quantize_expert_q8_1
        };
        self.launch("quantize expert activations to Q8", |_| unsafe {
            quantize(input, output, columns as u32, tokens)
        })?;
        if let Some(profile) = &mut self.profile
            && !legacy
        {
            profile.stats.expert_q8_1_blocks += (columns / 32) as u64 * u64::from(tokens);
        }
        Ok(())
    }

    pub(crate) fn use_legacy_expert_q8(&mut self) {
        self.legacy_expert_q8 = true;
    }

    fn record_q8_expert_products(&mut self, products: u64) {
        if let Some(profile) = &mut self.profile {
            profile.stats.q8_expert_products += products;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(feature = "hip")]
    #[test]
    #[ignore = "requires HIP"]
    fn index_low_norm_matches_host() -> io::Result<()> {
        let mut gpu = PackedMatvec::new(4096, 7680, 1280)?;
        let mut v: Vec<f32> = (0..7680)
            .map(|i| {
                if i < 1280 {
                    0.
                } else {
                    ((i * 37 % 123) as f32 - 60.) / 31.
                }
            })
            .collect();
        let w: Vec<f32> = (0..1280).map(|i| (i % 13) as f32 / 11.).collect();
        let src = gpu.input.address;
        let weights = gpu.output.address;
        gpu.upload_activation(src, &v)?;
        gpu.upload_activation(weights, &w)?;
        gpu.launch("index RMS test", |_| unsafe {
            ds_gpu_index_rms(src, weights, 1280, 1e-20, 6)
        })?;
        let mut actual = vec![0f32; v.len()];
        gpu.download_bytes(src, actual.as_mut_ptr().cast(), v.len() * 4)?;
        for row in v.chunks_exact_mut(1280) {
            let scale = (row.iter().map(|x| x * x).sum::<f32>() / 1280. + 1e-20)
                .sqrt()
                .recip();
            for (x, y) in row.iter_mut().zip(&w) {
                *x *= y * scale;
            }
        }
        for (x, y) in v.iter().zip(actual) {
            assert_eq!(x.to_bits(), y.to_bits());
        }
        Ok(())
    }

    use crate::packed_gpu::{ds_gpu_download, ds_gpu_upload};

    #[cfg(feature = "hip")]
    #[test]
    #[ignore = "requires HIP"]
    fn ordered_down_matches_separate_quantization() -> io::Result<()> {
        const M: usize = 64;
        const N: usize = 512;
        for n in [128usize, 129, 144, 257] {
            let mut x: Vec<f32> = (0..n * N)
                .map(|i| ((i * 43 % 311) as f32 - 138.) * 0.013)
                .collect();
            x[..32].fill(0.);
            x[33] = f32::INFINITY;
            x[64] = f32::NAN;
            let input = Buffer::new(x.len() * 4)?;
            let q = Buffer::new(x.len() / 32 * 36)?;
            let uses: Vec<_> = (0..n)
                .map(|i| PrefillUse {
                    token: i as u32,
                    slot: (n - i - 1) as u32,
                    scale: 1.,
                })
                .collect();
            let routes = Buffer::new(size_of_val(&uses[..]))?;
            let output = Buffer::new(n * M * 4)?;
            let scratch = Buffer::new((M + n.next_multiple_of(16)) * N / 8 * 12)?;
            let read = || -> io::Result<Vec<u32>> {
                let mut y = vec![0u32; n * M];
                check("read down", unsafe {
                    ds_gpu_download(y.as_mut_ptr().cast(), output.address, output.bytes)
                })?;
                Ok(y)
            };
            unsafe {
                check(
                    "upload down",
                    ds_gpu_upload(input.address, x.as_ptr().cast(), input.bytes),
                )?;
                check(
                    "upload uses",
                    ds_gpu_upload(routes.address, uses.as_ptr().cast(), routes.bytes),
                )?;
                check(
                    "quantize",
                    ds_gpu_quantize_expert_q8_1(input.address, q.address, N as u32, n as u32),
                )?;
            }
            for (kind, bytes) in [(17, 74), (22, 82)] {
                let mut data = vec![0u8; M * N / 256 * bytes];
                for (i, b) in data.chunks_exact_mut(bytes).enumerate() {
                    b[..2].copy_from_slice(&0x1800u16.to_le_bytes());
                    for (j, v) in b[2..].iter_mut().enumerate() {
                        *v = (i * 73 + j * 31) as u8;
                    }
                }
                let w = upload(&data)?;
                unsafe {
                    check(
                        "reference down",
                        ds_gpu_prefill_expert_q8(
                            kind,
                            w.address,
                            std::ptr::null(),
                            q.address,
                            output.address,
                            routes.address,
                            M as u32,
                            N as u32,
                            n as u32,
                            true,
                            scratch.address,
                            scratch.bytes,
                            true,
                            false,
                            false,
                        ),
                    )?;
                    let reference = read()?;
                    check("clear output", ds_gpu_zero(output.address, output.bytes))?;
                    check("clear scratch", ds_gpu_zero(scratch.address, scratch.bytes))?;
                    for bytes in [scratch.bytes - 1, scratch.bytes] {
                        let mut used = false;
                        check(
                            "fused down",
                            ds_gpu_try_ordered_down(
                                kind,
                                w.address,
                                input.address,
                                output.address,
                                routes.address,
                                M as u32,
                                N as u32,
                                n as u32,
                                scratch.address,
                                bytes,
                                &mut used,
                            ),
                        )?;
                        assert_eq!(used, n > 128 && bytes == scratch.bytes);
                        if used {
                            assert_eq!(read()?, reference);
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires the configured GPU"]
    fn inline_routes_preserve_q8_blocks_and_slots() -> io::Result<()> {
        let read = |b: &Buffer| -> io::Result<Vec<u32>> {
            let mut dst = vec![0u32; b.bytes / 4];
            check("read packed batch", unsafe {
                ds_gpu_download(dst.as_mut_ptr().cast(), b.address, b.bytes)
            })?;
            Ok(dst)
        };
        for n in [1, 2, 5, 6] {
            let values: Vec<f32> = (0..n * 512).map(|i| (i % 101) as f32 - 50.).collect();
            let input = Buffer::new(values.len() * 4)?;
            let blocks = Buffer::new(values.len() / 32 * 36)?;
            let reference = Buffer::new(blocks.bytes)?;
            let uses: Vec<_> = (0..n * 7)
                .map(|i| PrefillUse {
                    token: (i % n) as u32,
                    slot: (7 * n - 1 - i) as u32,
                    scale: (i as f32 + 1.) / 43.,
                })
                .collect();
            let routes = Buffer::new(size_of_val(uses.as_slice()))?;
            unsafe {
                check(
                    "upload input",
                    ds_gpu_upload(input.address, values.as_ptr().cast(), input.bytes),
                )?;
                check(
                    "pack reference",
                    ds_gpu_quantize_expert_q8_1(input.address, reference.address, 512, n as u32),
                )?;
                check(
                    "pack with routing",
                    ds_gpu_quantize_routed_q8_1(
                        input.address,
                        blocks.address,
                        512,
                        n as u32,
                        routes.address,
                        uses.as_ptr(),
                        uses.len() as u32,
                    ),
                )?;
            }
            assert_eq!(read(&blocks)?, read(&reference)?);
            for (row, expected) in read(&routes)?.chunks_exact(3).zip(uses) {
                assert_eq!(
                    row,
                    [expected.token, expected.slot, expected.scale.to_bits()]
                );
            }
        }
        Ok(())
    }

    #[cfg(feature = "hip")]
    #[test]
    #[ignore = "requires HIP"]
    fn prefill_ahead_matches_demand_with_resident_and_missing_experts() -> io::Result<()> {
        check_ahead(false)
    }

    #[cfg(feature = "hip")]
    #[test]
    #[ignore = "requires HIP and io_uring"]
    fn uring_matches_demand_in_prefill_and_decode() -> io::Result<()> {
        check_ahead(true)
    }

    // Seven contributions per token cross 65535 slots in a single 16K pass.
    #[test]
    #[ignore = "requires the configured GPU"]
    fn wide_expert_slots_match_two_half_batches() -> io::Result<()> {
        let model = q8_fixture("wide")?;
        let mut gpu = PackedMatvec::new(4096, 32, 32)?.with_expert_scratch(32, 4096, 7)?;
        gpu.reserve_prefill(16384, 32, true)?;
        let input = (0..16384 * 32)
            .map(|i| ((i * 13 % 113) as f32 - 55.) / 127.)
            .collect::<Vec<_>>();
        let mut run = |input: &[f32]| run_fixture(&mut gpu, &model, input);
        let full = run(&input)?;
        assert!(full.iter().any(|&v| v != 0.));
        for (part, expected) in input
            .chunks_exact(8192 * 32)
            .zip(full.chunks_exact(8192 * 32))
        {
            assert_eq!(run(part)?, expected);
        }
        Ok(())
    }

    fn run_fixture(gpu: &mut PackedMatvec, model: &Gguf, input: &[f32]) -> io::Result<Vec<f32>> {
        let n = input.len() / 32;
        let uses = (0..7)
            .flat_map(|slot| {
                (0..n).map(move |i| PrefillUse {
                    token: i as u32,
                    slot: (i * 7 + slot) as u32,
                    scale: 0.25,
                })
            })
            .collect::<Vec<_>>();
        let experts = (0usize..7)
            .map(|i| PrefillExpert {
                expert: Expert {
                    sources: ["gate", "up", "down"].map(|name| (name, (i % 6 * 32) as u64)),
                    routed: i.checked_sub(1).map(|id| (0, id)),
                    scale: 1.,
                },
                uses: i * n..(i + 1) * n,
            })
            .collect::<Vec<_>>();
        gpu.sum_prefill_experts(
            model,
            ExpertInputs::Host(input),
            &uses,
            &experts,
            None,
            None,
        )
    }

    #[cfg(feature = "hip")]
    #[test]
    #[ignore = "requires the configured GPU"]
    fn prefill_loan_reclaims_before_wide_batches() -> io::Result<()> {
        use crate::packed_gpu::{RoutedCacheProfile, RoutedWeights, resident::ALIGNMENT};
        let model = q8_fixture("loan")?;
        let mut gpu = PackedMatvec::new(4096, 32, 32)?.with_expert_scratch(32, 4096, 7)?;
        gpu.reserve_prefill(1024, 32, true)?;
        let input = (0..1024 * 32)
            .map(|i| ((i * 13 % 113) as f32 - 55.) / 127.)
            .collect::<Vec<_>>();
        let expected = run_fixture(&mut gpu, &model, &input)?;
        let stride = 3 * (32usize * 34).next_multiple_of(ALIGNMENT);
        gpu.routed = RoutedWeights::new(
            &model,
            &[["gate", "up", "down"]],
            RoutedCacheProfile::default(),
            4 * stride,
        )?;
        if std::env::var("HAYASE_PREFILL_LOAN").as_deref() == Ok("0") {
            assert_eq!(gpu.prefill.as_ref().unwrap().loan_rows, None);
            gpu.prefill.as_mut().unwrap().loan_rows = Some(512);
        }
        assert_eq!(gpu.prefill.as_ref().unwrap().loan_rows, Some(512));
        for n in [512, 3, 513, 1, 1024, 512] {
            let actual = run_fixture(&mut gpu, &model, &input[..n * 32])?;
            assert_eq!(actual, expected[..n * 32]);
            assert_eq!(
                gpu.routed.as_ref().unwrap().claimable_slots(0),
                if n <= 512 { 6 } else { 4 }
            );
        }
        // Six queries need 144000 floats, crossing the loan at 114688.
        let bank = crate::packed_gpu::IndexKeys::reserve(24000, false)?;
        bank.store_batch(&mut gpu, 0, &vec![0.25; 24000 * 128])?;
        let scores =
            bank.score_batch(&mut gpu, &vec![0.5; 6 * 4096], &[1.; 6 * 32], 24000.into())?;
        assert!(scores.iter().all(|&x| x == 512.));
        assert_eq!(run_fixture(&mut gpu, &model, &input[..96])?, expected[..96]);
        gpu.reserve_prefill(512, 32, true)?;
        assert_eq!(gpu.routed.as_ref().unwrap().claimable_slots(0), 4);
        assert_eq!(run_fixture(&mut gpu, &model, &input[..96])?, expected[..96]);
        Ok(())
    }

    fn q8_fixture(tag: &str) -> io::Result<Gguf> {
        q8_fixture_with_rows(tag, 32)
    }

    fn q8_fixture_with_rows(tag: &str, rows: u64) -> io::Result<Gguf> {
        use std::{fs::File, io::Write};
        let path =
            std::env::temp_dir().join(format!("hayase-prefill-{tag}-{}-gguf", std::process::id()));
        let mut file = File::create_new(&path)?;
        let names = ["gate", "up", "down"];
        let mut header = Vec::from(*b"GGUF");
        header.extend(3u32.to_le_bytes());
        header.extend(3u64.to_le_bytes());
        header.extend(0u64.to_le_bytes());
        for (index, name) in names.iter().enumerate() {
            header.extend((name.len() as u64).to_le_bytes());
            header.extend(name.as_bytes());
            header.extend(3u32.to_le_bytes());
            for n in [32u64, rows, 6] {
                header.extend(n.to_le_bytes());
            }
            header.extend(8u32.to_le_bytes());
            header.extend((index as u64 * rows * 34 * 6).to_le_bytes());
        }
        header.resize(header.len().next_multiple_of(32), 0);
        file.write_all(&header)?;
        for block in 0..(3 * 6 * rows as usize) {
            file.write_all(&[0, 0x20])?;
            let codes = std::array::from_fn::<u8, 32, _>(|j| ((block * 17 + j * 13) % 251) as u8);
            file.write_all(&codes)?;
        }
        file.sync_data()?;
        let model = Gguf::open(&path)?;
        std::fs::remove_file(&path)?;

        Ok(model)
    }

    #[cfg(feature = "hip")]
    #[test]
    #[ignore = "requires HIP"]
    fn tiled_index_queries_match_single_rows() -> io::Result<()> {
        const WIDTH: usize = 5120;
        const ROWS: usize = 1280;
        const N: usize = 17;
        let mut state = 731u32;
        let mut next = || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            state
        };
        let input: Vec<_> = (0..N * WIDTH)
            .map(|_| next() as i32 as f32 / 2147483648.)
            .collect();
        let mut gpu = PackedMatvec::new(4, WIDTH * N, ROWS * N)?;
        gpu.upload_activation(gpu.input.address, &input)?;
        for (kind, elements, bytes, scale) in [
            (TensorType::Q8_0, 32, 34, 0),
            (TensorType::Q6K, 256, 210, 208),
            (TensorType::Q5K, 256, 176, 0),
        ] {
            let mut data: Vec<u8> = (0..ROWS * WIDTH / elements * bytes)
                .map(|_| (next() >> 24) as u8)
                .collect();
            for block in data.chunks_exact_mut(bytes) {
                if kind == TensorType::Q5K {
                    block[3] = 0x24;
                }
                block[scale + 1] = 0x20 + (next() % 16) as u8;
            }
            let weights = Buffer::new(data.len())?;
            check("upload index test weights", unsafe {
                ds_gpu_upload(weights.address, data.as_ptr().cast(), data.len())
            })?;
            for i in 0..N {
                gpu.matvec(
                    kind,
                    weights.address,
                    gpu.input.at(i * WIDTH * 4),
                    gpu.output.at(i * ROWS * 4),
                    (WIDTH, ROWS, false),
                )?;
            }
            let mut expected = vec![0.0f32; ROWS * N];
            gpu.download(&mut expected)?;
            for batch in [1, 2, 3, 4, 5, 6, 8, 15, 16, N] {
                let mut actual = vec![f32::NAN; ROWS * N];
                gpu.upload_activation(gpu.output.address, &actual)?;
                check("project index test rows", unsafe {
                    ds_gpu_index_projection(
                        kind as u32,
                        weights.address,
                        gpu.input.address,
                        gpu.output.address,
                        ROWS as u32,
                        WIDTH as u32,
                        batch as u32,
                    )
                })?;
                gpu.download(&mut actual)?;
                let (written, tail) = actual.split_at(batch * ROWS);
                assert!(tail.iter().all(|x| x.is_nan()));
                assert!(
                    written
                        .iter()
                        .zip(&expected)
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                );
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires the configured GPU"]
    fn projected_index_scores_match_host_rotation() -> io::Result<()> {
        use crate::packed_gpu::IndexKeys;
        let model = q8_fixture_with_rows("index-rotary", 4096)?;
        let mut gpu =
            PackedMatvec::new(34 * 4096, 4096, 4096)?.with_expert_scratch(4096, 128, 7)?;
        gpu.reserve_prefill(5, 4096, false)?;
        let mut state = 333u32;
        let mut sample = || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            state as i32 as f32 / 2147483648.
        };
        let keys: Vec<_> = (0..517 * 128).map(|_| sample()).collect();
        let inputs: Vec<_> = (0..6 * 32).map(|_| sample()).collect();
        gpu.test_residual_input(&inputs, 32)?;
        for n in [1, 3, 5] {
            let low: Vec<_> = (0..n * 32).map(|_| sample()).collect();
            let phases: Vec<[[f32; 2]; 32]> = (0..n)
                .map(|_| std::array::from_fn(|_| [sample(), sample()]))
                .collect();
            let mut q = gpu.index_projection(&model, "gate", IndexInput::Host(&low), 32, 4096)?;
            for (query, phase) in q.chunks_exact_mut(4096).zip(&phases) {
                for head in query.chunks_exact_mut(128) {
                    for (pair, &[sin, cos]) in
                        head[64..].as_chunks_mut::<2>().0.iter_mut().zip(phase)
                    {
                        let [x, y] = *pair;
                        *pair = [x * cos - y * sin, x * sin + y * cos];
                    }
                }
            }
            let w = gpu.index_projection(
                &model,
                "up",
                IndexInput::Host(&inputs[32..(1 + n) * 32]),
                32,
                32,
            )?;
            for half in [false, true] {
                let bank = IndexKeys::reserve(517, half)?;
                bank.store_batch(&mut gpu, 0, &keys)?;
                let expected = bank.score_batch(&mut gpu, &q, &w, 517.into())?;
                let mut actual = vec![f32::NAN; expected.len()];
                assert!(bank.projected_scores(
                    &mut gpu,
                    (&model, ["gate", "up"]),
                    1..1 + n,
                    IndexLow::Host(&low),
                    &phases,
                    (&mut actual, 517.into()),
                )?);
                assert_eq!(actual.len(), expected.len());
                assert!(
                    actual
                        .iter()
                        .zip(expected)
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                );
            }
        }
        Ok(())
    }

    #[cfg(feature = "hip")]
    #[test]
    #[ignore = "requires HIP"]
    fn draft_embedding_streams_match_individual_lookups() -> io::Result<()> {
        let model = q8_fixture("embedding")?;
        let mut gpu = PackedMatvec::new(4096, 32, 32)?;
        let ids = [31, 0, 31, 7, 5];
        gpu.test_residual_input(&[0.; 5 * 32], 32)?;
        for n in 1..=ids.len() {
            gpu.start_embedding_batch(&model, "gate", &ids[..n])?;
            for (row, &id) in ids[..n].iter().enumerate() {
                let mut expected = [0.; 32];
                gpu.unpack_row(&model, "gate", u64::from(id), &mut expected)?;
                let mut actual = [0.; 128];
                gpu.read_residual_streams(row, &mut actual)?;
                for stream in actual.as_chunks::<32>().0 {
                    assert_eq!(stream.map(f32::to_bits), expected.map(f32::to_bits));
                }
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires the configured GPU"]
    fn unranked_warmup_requires_room_for_every_expert() -> io::Result<()> {
        use crate::packed_gpu::{RoutedCacheProfile, RoutedWeights, resident::ALIGNMENT};
        let model = q8_fixture("warm-all")?;
        let names = [["gate", "up", "down"]];
        let stride = 3 * (32usize * 34).next_multiple_of(ALIGNMENT);
        for (slots, warm, expected) in [(5, true, 0), (6, false, 0), (6, true, 6)] {
            let profile = RoutedCacheProfile {
                warm,
                ..Default::default()
            };
            let mut cache = RoutedWeights::new(&model, &names, profile, slots * stride)?.unwrap();
            let mut seen = Vec::new();
            cache.preload(&model, &names, profile, |expert, _| {
                seen.push(expert.routed.unwrap().1);
                Ok(())
            })?;
            assert_eq!(seen, (0..expected).collect::<Vec<_>>());
            for id in 0..6 {
                assert_eq!(cache.is_resident(0, id), id < expected);
            }
        }
        Ok(())
    }

    #[cfg(feature = "hip")]
    #[test]
    #[ignore = "requires HIP and direct I/O"]
    fn direct_cache_keeps_disk_only_experts_over_old_host_hits() -> io::Result<()> {
        use crate::packed_gpu::{RoutedCacheProfile, RoutedWeights, resident::ALIGNMENT};
        let model = q8_fixture("eviction")?;
        let names = [["gate", "up", "down"]];
        let counts = [vec![6, 5, 4, 3, 2, 1]];
        let stride = 3 * (32usize * 34).next_multiple_of(ALIGNMENT);
        for direct in [false, true] {
            let mut gpu = PackedMatvec::new(4096, 32, 32)?;
            gpu.routed =
                RoutedWeights::new(&model, &names, RoutedCacheProfile::default(), 4 * stride)?;
            if direct {
                gpu.open_direct_shards(&model)?;
            }
            gpu.load_host_experts_with_budget(&model, &names, &counts, || stride, false)?;
            assert_eq!(gpu.preloaded_host_experts(), 1);
            let cache = gpu.routed.as_mut().unwrap();
            // Oldest first: disk-only, host-backed, two recent disk-only.
            for id in [1, 0, 2, 3, 4] {
                let claim = cache.claim(0, id).unwrap();
                cache.complete(claim, true);
            }
            assert_eq!(cache.is_resident(0, 1), direct);
            assert_eq!(cache.is_resident(0, 0), !direct);
            for id in 2..=4 {
                assert!(cache.is_resident(0, id));
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires the configured GPU"]
    fn index_projection_matches_host_for_nonzero_residual_range() -> io::Result<()> {
        let model = q8_fixture("index")?;
        let mut gpu = PackedMatvec::new(4096, 32, 32)?.with_expert_scratch(32, 4096, 7)?;
        gpu.reserve_prefill(5, 32, true)?;
        let input = (0..5 * 32)
            .map(|i| ((i * 13 % 113) as f32 - 55.) / 127.)
            .collect::<Vec<_>>();
        gpu.test_residual_input(&input, 32)?;
        let expected =
            gpu.index_projection(&model, "gate", IndexInput::Host(&input[32..128]), 32, 32)?;
        let actual = gpu.index_projection(&model, "gate", IndexInput::Residual(1..4), 32, 32)?;
        assert_eq!(actual.len(), 96);
        assert!(expected.iter().any(|x| *x != 0.));
        for (x, y) in expected.iter().zip(actual) {
            assert_eq!(x.to_bits(), y.to_bits());
        }
        for range in [0..0, 3..6] {
            assert!(
                gpu.index_projection(&model, "gate", IndexInput::Residual(range), 32, 32)
                    .is_err()
            );
        }
        // Keep the allocation intact, but report one float less capacity.
        gpu.prefill.as_mut().unwrap().input.bytes -= size_of::<f32>();
        let error = gpu
            .index_projection(&model, "gate", IndexInput::Host(&input), 32, 32)
            .unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::InvalidInput);
        assert!(error.to_string().contains("index input needs 640 bytes"));
        Ok(())
    }

    #[cfg(feature = "hip")]
    fn check_ahead(ring: bool) -> io::Result<()> {
        use crate::packed_gpu::{RoutedCacheProfile, WeightCacheBudget};
        let model = q8_fixture(if ring { "ring" } else { "ahead" })?;
        let names = ["gate", "up", "down"];
        const TOKENS: usize = 32;
        let uses = (0..7)
            .flat_map(|slot| {
                (0..TOKENS).map(move |token| PrefillUse {
                    token: token as u32,
                    slot: (token * 7 + slot) as u32,
                    scale: 0.25,
                })
            })
            .collect::<Vec<_>>();
        let groups = (0usize..7)
            .map(|i| {
                let route = i.checked_sub(1);
                PrefillExpert {
                    expert: Expert {
                        sources: names.map(|name| (name, (route.unwrap_or(0) * 32) as u64)),
                        routed: route.map(|id| (0, id)),
                        scale: 1.,
                    },
                    uses: i * TOKENS..(i + 1) * TOKENS,
                }
            })
            .collect::<Vec<_>>();
        let counts = [vec![6, 5, 4, 3, 2, 1]];
        let run = |ahead: bool, preload: bool| -> io::Result<Vec<f32>> {
            let mut gpu = PackedMatvec::new(4096, 32, 32)?
                .with_expert_scratch(32, 4096, 7)?
                .with_weight_cache_rounding(
                    &model,
                    vec![],
                    &[names],
                    RoutedCacheProfile {
                        counts: preload.then_some(&counts),
                        ..Default::default()
                    },
                    WeightCacheBudget {
                        limit: Some(1 << 20),
                        headroom: Some(256 << 20),
                    },
                    |_| false,
                )?;
            gpu.enable_weight_copy_stream()?;
            gpu.set_fused_expert_gate_up(true);
            gpu.reserve_prefill(TOKENS, 32, true)?;
            if ahead {
                if ring {
                    gpu.enable_io_uring(&model, None)?;
                } else {
                    gpu.enable_expert_read_ahead(&model)?;
                }
                gpu.set_weight_read_threads(3)?;
            }
            gpu.enable_profile()?;
            let input = (0..TOKENS * 32)
                .map(|i| ((i * 13 % 113) as f32 - 55.) / 127.)
                .collect::<Vec<_>>();
            let pass = |gpu: &mut PackedMatvec| {
                gpu.sum_prefill_experts(
                    &model,
                    ExpertInputs::Host(&input),
                    &uses,
                    &groups,
                    None,
                    None,
                )
            };
            if ahead && !preload {
                gpu.look_ahead(
                    &model,
                    &[groups[1].expert.clone(), groups[2].expert.clone()],
                )?;
                assert_eq!(gpu.predictions, 2);
            }
            let first = pass(&mut gpu)?;
            let stats = gpu.take_profile();
            if ahead {
                assert_eq!(
                    stats.io_uring_reads,
                    if ring {
                        3 * stats.expert_read_ahead_hits
                    } else {
                        0
                    }
                );
                // The first two reads are queued before compute. If every
                // buffer is still in flight, later misses run on demand.
                let misses = 6 - gpu.preloaded_experts() as u64;
                assert!((2..=misses).contains(&stats.expert_read_ahead_hits));
                assert_eq!(
                    stats.expert_read_ahead_bytes as u64,
                    stats.expert_read_ahead_hits * 3 * 32 * 34
                );
            } else {
                assert_eq!(stats.expert_read_ahead_hits, 0);
            }
            assert!(first.iter().any(|&x| x != 0.));
            assert_eq!(first, pass(&mut gpu)?);
            assert_eq!(gpu.take_profile().expert_read_ahead_hits, 0);
            Ok(first)
        };
        let reference = run(false, false)?;
        assert_eq!(reference, run(true, false)?);
        assert_eq!(reference, run(true, true)?);

        // Exercise the device-residual path with real registered pages,
        // a partial host cache, then all hits on the second token.
        let single =
            |batch: bool, host_count: usize, file: bool, direct: bool| -> io::Result<Vec<f32>> {
                let mut gpu = PackedMatvec::new(4096, 32, 32)?
                    .with_expert_scratch(32, 4096, 7)?
                    .with_weight_cache_rounding(
                        &model,
                        vec![],
                        &[names],
                        RoutedCacheProfile::default(),
                        WeightCacheBudget {
                            limit: Some(1 << 20),
                            headroom: Some(256 << 20),
                        },
                        |_| false,
                    )?;
                gpu.enable_weight_copy_stream()?;
                gpu.set_fused_expert_gate_up(true);
                gpu.reserve_prefill(1, 32, true)?;
                if batch {
                    gpu.enable_resident_expert_batch(32)?;
                    if ring {
                        if direct {
                            gpu.open_direct_shards(&model)?;
                        }
                        gpu.enable_io_uring(&model, None)?;
                    } else {
                        gpu.enable_expert_read_ahead(&model)?;
                    }
                    let page = super::super::file_pages::page_size()?;
                    let stride = if file {
                        6 * page
                    } else {
                        (3usize * 32 * 34).next_multiple_of(super::super::resident::ALIGNMENT)
                    };
                    gpu.load_host_experts_with_budget(
                        &model,
                        &[names],
                        &counts,
                        || host_count * stride,
                        file,
                    )?;
                    assert_eq!(gpu.preloaded_host_experts(), host_count);
                    assert_eq!(
                        gpu.host_experts.as_ref().unwrap().backing(),
                        if file { "file" } else { "copy" }
                    );
                }
                gpu.test_residual_input(&[0.25; 32], 32)?;
                gpu.enable_profile()?;
                let slots: Vec<_> = (0..7).map(|i| uses[i * TOKENS]).collect();
                let plan: Vec<_> = groups
                    .iter()
                    .enumerate()
                    .map(|(i, g)| PrefillExpert {
                        expert: Expert {
                            sources: g.expert.sources,
                            routed: g.expert.routed,
                            scale: 1.0,
                        },
                        uses: i..i + 1,
                    })
                    .collect();
                let pass = |gpu: &mut PackedMatvec| -> io::Result<Vec<f32>> {
                    gpu.sum_prefill_experts(
                        &model,
                        ExpertInputs::Residual {
                            rows: 1,
                            verification: false,
                        },
                        &slots,
                        &plan,
                        Some(SharedExpertEdit::Device(0.)),
                        None,
                    )
                };
                let first = pass(&mut gpu)?;
                let stats = gpu.take_profile();
                if batch {
                    assert_eq!(stats.host_expert_cache_hits, host_count as u64);
                    assert!(stats.split_down_batches > 0 && stats.split_down_bytes > 0);
                    if ring {
                        let misses = 6 - host_count as u64;
                        assert!((misses.min(2)..=misses).contains(&stats.expert_read_ahead_hits));
                        assert_eq!(stats.io_uring_reads, 3 * stats.expert_read_ahead_hits);
                        assert_eq!(stats.io_uring_fallback_bytes, 0);
                    } else {
                        assert_eq!(stats.expert_read_ahead_hits, 0);
                    }
                }
                assert!(first.iter().any(|v| *v != 0.));
                assert_eq!(first, pass(&mut gpu)?);
                assert_eq!(gpu.take_profile().routed_expert_cache_hits, 6);
                Ok(first)
            };
        let reference = single(false, 0, false, false)?;
        for count in [2, 5, 6] {
            assert_eq!(reference, single(true, count, true, false)?);
            assert_eq!(reference, single(true, count, false, false)?);
            if ring {
                assert_eq!(reference, single(true, count, false, true)?);
            }
        }

        // Single-token decode shares the reader. Mix host hits and disk
        // misses and check that queued reads never bypass the host cache.
        let experts = groups.into_iter().map(|g| g.expert).collect::<Vec<_>>();
        let decode = |host: bool, ahead: bool| -> io::Result<[f32; 32]> {
            let mut gpu = PackedMatvec::new(4096, 32, 32)?
                .with_expert_scratch(32, 4096, 7)?
                .with_weight_cache_rounding(
                    &model,
                    vec![],
                    &[names],
                    RoutedCacheProfile::default(),
                    WeightCacheBudget {
                        limit: Some(1 << 20),
                        headroom: Some(256 << 20),
                    },
                    |_| false,
                )?;
            gpu.enable_weight_copy_stream()?;
            gpu.set_fused_expert_gate_up(true);
            if host {
                gpu.load_host_experts_with_budget(&model, &[names], &counts, || 2 * 3328, false)?;
                assert_eq!(gpu.preloaded_host_experts(), 2);
            }
            if ahead {
                gpu.enable_expert_read_ahead(&model)?;
            }
            gpu.enable_profile()?;
            let mut output = [0.; 32];
            assert!(gpu.sum_experts(
                &model,
                &experts,
                &[0.25; 32],
                &mut output,
                None::<fn(&mut [f32])>
            )?);
            let stats = gpu.take_profile();
            assert_eq!(stats.host_expert_cache_hits, if host { 2 } else { 0 });
            if ahead {
                assert!((2..=4).contains(&stats.expert_read_ahead_hits));
            }
            assert!(output.iter().any(|&x| x != 0.));
            Ok(output)
        };
        let expected = decode(false, false)?;
        assert_eq!(expected, decode(true, false)?);
        assert_eq!(expected, decode(true, true)?);
        Ok(())
    }

    fn upload(data: &[u8]) -> io::Result<Buffer> {
        let buf = Buffer::new(data.len())?;
        check("upload IQ test data", unsafe {
            ds_gpu_upload(buf.address, data.as_ptr().cast(), data.len())
        })?;
        Ok(buf)
    }

    #[test]
    #[ignore = "requires the configured GPU"]
    fn iq1_selectors_match_every_host_grid_entry_and_shift() -> io::Result<()> {
        const ROWS: usize = 4096;
        let mut weights = vec![0u8; ROWS * 50];
        for (row, block) in weights.chunks_exact_mut(50).enumerate() {
            block[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
            block[2] = row as u8;
            block[34] = ((row >> 8) & 7) as u8;
            block[35] = if row >= 2048 { 0x80 } else { 0 };
        }
        check_iq_selectors(TensorType::Iq1S, &weights)
    }

    #[test]
    #[ignore = "requires the configured GPU"]
    fn iq2xxs_selectors_match_every_magnitude_and_sign_combination() -> io::Result<()> {
        let mut weights = vec![0u8; 32768 * 66];
        for (code, block) in weights.chunks_exact_mut(66).enumerate() {
            block[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
            block[2] = code as u8;
            block[6] = (code >> 8) as u8;
        }
        check_iq_selectors(TensorType::Iq2Xxs, &weights)
    }

    #[test]
    #[ignore = "requires the configured GPU"]
    fn iq2xs_selectors_match_every_magnitude_and_sign_combination() -> io::Result<()> {
        let mut weights = vec![0u8; 65536 * 74];
        for (code, block) in weights.chunks_exact_mut(74).enumerate() {
            block[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
            block[2..4].copy_from_slice(&(code as u16).to_le_bytes());
        }
        check_iq_selectors(TensorType::Iq2Xs, &weights)
    }

    #[test]
    #[ignore = "requires the configured GPU"]
    fn iq1_m_groups_match_host_scales_and_grid() -> io::Result<()> {
        let mut weights = vec![0u8; 256 * 56];
        for (row, b) in weights.chunks_exact_mut(56).enumerate() {
            for (j, v) in b.iter_mut().enumerate() {
                *v = (row * 73 + j * 29 + row / 11) as u8;
            }
            // All four fragments of the FP16 base and all 16 local
            // scales are exercised, including the last byte in the block.
            for j in 0..4 {
                b[49 + j * 2] = (b[49 + j * 2] & 15) | (((0x3a87u16 >> (4 * j)) as u8 & 15) << 4);
            }
        }
        for start in (0..256).step_by(8) {
            check_iq_group(TensorType::Iq1M, &weights, start)?;
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires the configured GPU"]
    fn mxfp4_pairs_match_e2m1_levels_and_shared_exponent() -> io::Result<()> {
        let mut weights = Vec::new();
        for row in 0..16 {
            for block in 0..8 {
                weights.push(121 + row + block);
                for lane in 0..16 {
                    let code = (row + lane) % 16;
                    weights.push(code | ((15 - code) << 4));
                }
            }
        }
        for start in (0..256).step_by(8) {
            check_iq_group(TensorType::MxFp4, &weights, start)?;
        }
        Ok(())
    }

    fn check_iq_selectors(kind: TensorType, weights: &[u8]) -> io::Result<()> {
        check_iq_group(kind, weights, 0)
    }

    fn check_iq_group(kind: TensorType, weights: &[u8], start: usize) -> io::Result<()> {
        let (elements, bytes) = kind.block();
        let stride = (256 / elements * bytes) as usize;
        let rows_count = weights.len() / stride;
        // Eight one-hot activations expose each signed byte before reduction.
        let mut codes = [[0u8; 8 * 36]; 8];
        let uses = std::array::from_fn::<_, 8, _>(|i| PrefillUse {
            token: i as u32,
            slot: i as u32,
            scale: 1.,
        });
        for (i, row) in codes.iter_mut().enumerate() {
            let chunk = (start / 32) * 36;
            row[chunk..chunk + 4].copy_from_slice(&1f32.to_le_bytes());
            row[chunk + 4 + start % 32 + i] = 1;
        }
        let matrix = upload(weights)?;
        let input = upload(codes.as_flattened())?;
        let routes = Buffer::new(size_of_val(&uses))?;
        let output = Buffer::new(rows_count * 8 * 4)?;
        let mut values = vec![0f32; rows_count * 8];
        unsafe {
            check(
                "upload IQ routes",
                ds_gpu_upload(routes.address, uses.as_ptr().cast(), routes.bytes),
            )?;
            // Exercise the short pair path for IQ2_XXS.
            let batch = if kind == TensorType::Iq2Xxs { 2 } else { 8 };
            for first in (0..8).step_by(batch) {
                check(
                    "run IQ rows",
                    ds_gpu_prefill_expert_q8(
                        kind as u32,
                        matrix.address,
                        std::ptr::null(),
                        input.at(first * codes[0].len()),
                        output.address,
                        routes.at(first * size_of::<PrefillUse>()),
                        rows_count as u32,
                        256,
                        batch as u32,
                        true,
                        std::ptr::null_mut(),
                        0,
                        false,
                        false,
                        false,
                    ),
                )?;
            }
            check(
                "read IQ rows",
                ds_gpu_download(values.as_mut_ptr().cast(), output.address, output.bytes),
            )?;
        }
        for (i, rows) in values.chunks_exact(rows_count).enumerate() {
            let mut x = [0.; 256];
            x[start + i] = 1.;
            for (row, block) in weights.chunks_exact(stride).enumerate() {
                let expected = if kind == TensorType::MxFp4 {
                    const LEVELS: [f32; 16] = [
                        0., 0.5, 1., 1.5, 2., 3., 4., 6., 0., -0.5, -1., -1.5, -2., -3., -4., -6.,
                    ];
                    let pos = start + i;
                    let code = (row + pos % 16) % 16;
                    let level = LEVELS[if pos % 32 < 16 { code } else { 15 - code }];
                    level * 2f32.powi(row as i32 + (pos / 32) as i32 - 6)
                } else {
                    crate::packed_gpu::cpu_expert::dot(kind, block, &x)
                };
                assert_eq!(rows[row], expected, "row {row}, lane {i}");
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires the configured GPU"]
    fn mixed_iq_batches_match_separate_pairs() -> io::Result<()> {
        const ROWS: usize = 17;
        const COLS: usize = 512;
        let mut input = vec![0; MAX_Q8_BATCH * (COLS / 32) * 36];
        for (i, block) in input.chunks_exact_mut(36).enumerate() {
            block[..4].copy_from_slice(&0.005f32.to_le_bytes());
            for (j, byte) in block[4..].iter_mut().enumerate() {
                *byte = (i * 19 + j * 7) as u8;
            }
        }
        let input = upload(&input)?;
        let output = Buffer::new(MAX_Q8_BATCH * ROWS * 4)?;
        for (kind, bytes) in [(16, 66), (17, 74), (18, 98), (19, 50), (22, 82)] {
            let stride = ROWS * (COLS / 256) * bytes;
            let mut data = vec![0; 4 * stride];
            for (i, block) in data.chunks_exact_mut(bytes).enumerate() {
                block[..2].copy_from_slice(&0x1800u16.to_le_bytes());
                for (j, byte) in block[2..].iter_mut().enumerate() {
                    *byte = (i * 71 + j * 13) as u8;
                }
            }
            let matrices = upload(&data)?;
            for groups in [
                &[3, 3][..],
                &[1, 4, 1],
                &[1, 1, 1, 3],
                &[4, 2],
                &[5, 1, 6],
                &[6, 6, 6, 6],
                &[2, 2, 2],
                &[1; MAX_Q8_BATCH],
                &[3; MAX_Q8_BATCH / 3],
                &[4; MAX_Q8_BATCH / 4],
            ] {
                let mut pairs = Vec::new();
                let mut first = 0;
                for (expert, &count) in groups.iter().enumerate() {
                    let weights = [expert % 4, (expert + 1) % 4, (expert + 2) % 4]
                        .map(|i| matrices.at(i * stride).cast_const());
                    for offset in (0..count).step_by(2) {
                        let len = (count - offset).min(2);
                        let start = first + offset;
                        let route = |i: u32| PrefillUse {
                            token: (i + 2) % 6,
                            slot: MAX_Q8_BATCH as u32 - 1 - i,
                            scale: 0.2 + i as f32 / 10.0,
                        };
                        pairs.push(Q8ExpertPair {
                            weights,
                            uses: [route(start), route(start + len - 1)],
                            hidden_slot: start,
                            count: len,
                        });
                    }
                    first += count;
                }
                for down in [false, true] {
                    let run = |chunk| -> io::Result<Vec<u32>> {
                        let mut bits = vec![0u32; MAX_Q8_BATCH * ROWS];
                        unsafe {
                            check("clear IQ batch", ds_gpu_zero(output.address, output.bytes))?;
                            for part in pairs.chunks(chunk) {
                                check(
                                    "apply IQ batch",
                                    ds_gpu_batched_expert_q8(
                                        kind,
                                        part.as_ptr(),
                                        part.len() as u32,
                                        input.address,
                                        output.address,
                                        ROWS as u32,
                                        COLS as u32,
                                        down,
                                        true,
                                    ),
                                )?;
                            }
                            check(
                                "read IQ batch",
                                ds_gpu_download(
                                    bits.as_mut_ptr().cast(),
                                    output.address,
                                    size_of_val(&bits[..]),
                                ),
                            )?;
                        }
                        Ok(bits)
                    };
                    let expected = run(1)?;
                    assert!(expected.iter().any(|&x| x != 0));
                    assert_eq!(
                        run(pairs.len())?,
                        expected,
                        "kind={kind} {groups:?} down={down}"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires the configured GPU"]
    fn q5k_shared_projections_match_individual_rows() -> io::Result<()> {
        #[cfg(feature = "cuda")]
        check_shared_float::<20>(TensorType::Q5K)?;
        check_shared_float::<18>(TensorType::Q5K)
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires GB10"]
    fn q6k_shared_projections_match_individual_rows() -> io::Result<()> {
        #[cfg(feature = "cuda")]
        check_shared_float::<64>(TensorType::Q6K)?;
        check_shared_float::<20>(TensorType::Q6K)
    }

    #[cfg(feature = "hip")]
    #[test]
    #[ignore = "requires GPU"]
    fn q5_shared_wmma_routes() -> io::Result<()> {
        check_shared_k_routes(TensorType::Q5K, 176)
    }

    #[cfg(feature = "hip")]
    #[test]
    #[ignore = "requires GPU"]
    fn q6_shared_wmma_routes() -> io::Result<()> {
        check_shared_k_routes(TensorType::Q6K, 210)
    }

    #[cfg(feature = "hip")]
    fn check_shared_k_routes(kind: TensorType, bytes: usize) -> io::Result<()> {
        const N: usize = 128;
        const K: usize = 512;
        const M: usize = 32;
        let mut data: Vec<_> = (0..M * K / 256 * bytes)
            .map(|i| (i * 71 + i / 13) as u8)
            .collect();
        for b in data.chunks_exact_mut(bytes) {
            if kind == TensorType::Q5K {
                b[..4].copy_from_slice(&[0, 0x30, 0, 0x34]);
            } else {
                b[208..].copy_from_slice(&0x2800u16.to_le_bytes());
                for scale in &mut b[192..208] {
                    *scale = (*scale & 7).wrapping_sub(4);
                }
            }
        }
        let w = upload(&data)?;
        let routes: Vec<_> = (0..N)
            .map(|i| PrefillUse {
                token: ((i + 1) % N) as u32,
                slot: (N - 1 - i) as u32,
                scale: 1.,
            })
            .collect();
        // Each 32-wide block has scale one, so Q8 packing is exact.
        let x: Vec<f32> = (0..N * K)
            .map(|i| {
                if i % 32 == 0 {
                    127.
                } else {
                    ((i * 17) % 249) as f32 - 124.
                }
            })
            .collect();
        let input = Buffer::new(x.len() * 4)?;
        let plan = Buffer::new(size_of_val(routes.as_slice()))?;
        let q = Buffer::new(N * K / 32 * 36)?;
        let out = Buffer::new(N * M * 4)?;
        unsafe {
            check(
                "inputs",
                ds_gpu_upload(input.address, x.as_ptr().cast(), input.bytes),
            )?;
            check(
                "routes",
                ds_gpu_upload(plan.address, routes.as_ptr().cast(), plan.bytes),
            )?;
            check(
                "pack",
                ds_gpu_quantize_expert_q8_1(input.address, q.address, K as u32, N as u32),
            )?;
            for down in [false, true] {
                let mut expected = vec![0f32; N * M];
                let mut actual = vec![0f32; N * M];
                check(
                    "reference",
                    ds_gpu_prefill_matvec(
                        kind as u32,
                        w.address,
                        input.address,
                        out.address,
                        plan.address,
                        M as u32,
                        K as u32,
                        N as u32,
                        down,
                        false,
                        false,
                    ),
                )?;
                check(
                    "reference result",
                    ds_gpu_download(expected.as_mut_ptr().cast(), out.address, out.bytes),
                )?;
                check("clear", ds_gpu_zero(out.address, out.bytes))?;
                check(
                    "shared matrix",
                    ds_gpu_prefill_expert_q8(
                        kind as u32,
                        w.address,
                        std::ptr::null(),
                        q.address,
                        out.address,
                        plan.address,
                        M as u32,
                        K as u32,
                        N as u32,
                        down,
                        std::ptr::null_mut(),
                        0,
                        true,
                        false,
                        false,
                    ),
                )?;
                check(
                    "result",
                    ds_gpu_download(actual.as_mut_ptr().cast(), out.address, out.bytes),
                )?;
                for (i, (a, b)) in actual.iter().zip(expected).enumerate() {
                    assert_eq!(*a, b, "down={down} at {i}");
                }
            }
        }
        Ok(())
    }

    fn check_shared_float<const ROWS: usize>(kind: TensorType) -> io::Result<()> {
        const N: usize = 48;
        const K: usize = 5120;
        let block = if kind == TensorType::Q6K { 210 } else { 176 };
        let bytes = ROWS * (K / 256) * block;
        let mut w = vec![0u8; 2 * bytes];
        for (i, b) in w.chunks_exact_mut(block).enumerate() {
            b[..4].copy_from_slice(&[1, 14, 17, 16]);
            for (j, v) in b[4..].iter_mut().enumerate() {
                *v = (i * 53 + j * 47) as u8;
            }
            if kind == TensorType::Q6K {
                b[208..].copy_from_slice(&0x1400u16.to_le_bytes());
            }
        }
        let w = upload(&w)?;
        let x: Vec<f32> = (0..K * N)
            .map(|j| ((17 * j % 213) as f32 - 106.) / 127.)
            .collect();
        let input = Buffer::new(x.len() * 4)?;
        let uses: Vec<_> = (0..N)
            .map(|j| PrefillUse {
                token: ((j + 1) % N) as u32,
                slot: (N - j - 1) as u32,
                scale: 0.1 + j as f32 / 23.,
            })
            .collect();
        let plan = Buffer::new(size_of_val(uses.as_slice()))?;
        let out = Buffer::new(N * ROWS * 4)?;
        unsafe {
            check(
                "upload activations",
                ds_gpu_upload(input.address, x.as_ptr().cast(), input.bytes),
            )?;
            check(
                "upload routes",
                ds_gpu_upload(plan.address, uses.as_ptr().cast(), plan.bytes),
            )?;
        }
        let run = |width: usize| -> io::Result<Vec<u32>> {
            let mut bits = vec![0u32; N * ROWS];
            unsafe {
                check("clear shared output", ds_gpu_zero(out.address, out.bytes))?;
                for i in (0..N).step_by(width) {
                    check(
                        "run shared gate",
                        ds_gpu_prefill_gate_up(
                            kind as u32,
                            w.address,
                            w.at(bytes),
                            input.address,
                            out.at(i * ROWS * 4),
                            plan.at(i * size_of::<PrefillUse>()),
                            ROWS as u32,
                            K as u32,
                            width.min(N - i) as u32,
                            width > N,
                        ),
                    )?;
                }
                check(
                    "read shared output",
                    ds_gpu_download(bits.as_mut_ptr().cast(), out.address, out.bytes),
                )?;
            }
            Ok(bits)
        };
        // A width above N selects the optional Tensor Core path for all
        // 48 tokens, including a partial final tile and permuted routes.
        let check_tensor = |actual: Vec<u32>, reference: &[u32]| {
            let mut error = 0.;
            let mut norm = 0.;
            for (a, &r) in actual.into_iter().zip(reference) {
                let r = f32::from_bits(r);
                error += (f32::from_bits(a) - r).powi(2);
                norm += r * r;
            }
            assert!(
                error < 1e-4 * norm,
                "relative RMS {}",
                (error / norm).sqrt()
            );
        };
        let expected = run(1)?;
        assert!(expected.iter().any(|b| *b != 0));
        for width in 2..=6 {
            assert_eq!(expected, run(width)?, "gate width {width}");
        }
        assert_eq!(expected, run(12)?);
        assert_eq!(expected, run(19)?);
        assert_eq!(expected, run(20)?);
        assert_eq!(expected, run(21)?);
        assert_eq!(expected, run(N)?);
        if ROWS == 64 {
            check_tensor(run(N + 1)?, &expected);
        }
        let down = |width: usize| -> io::Result<Vec<u32>> {
            let mut bits = vec![0u32; N * ROWS];
            unsafe {
                check("clear shared down", ds_gpu_zero(out.address, out.bytes))?;
                for i in (0..N).step_by(width) {
                    check(
                        "run shared down",
                        ds_gpu_prefill_matvec(
                            kind as u32,
                            w.address,
                            input.at(i * K * 4),
                            out.address,
                            plan.at(i * size_of::<PrefillUse>()),
                            ROWS as u32,
                            K as u32,
                            width.min(N - i) as u32,
                            true,
                            true,
                            width > N,
                        ),
                    )?;
                }
                check(
                    "read shared down",
                    ds_gpu_download(bits.as_mut_ptr().cast(), out.address, out.bytes),
                )?;
            }
            Ok(bits)
        };
        let expected = down(2)?;
        assert!(expected.iter().any(|b| *b != 0));
        for width in 3..=6 {
            assert_eq!(expected, down(width)?, "down width {width}");
        }
        assert_eq!(expected, down(19)?);
        assert_eq!(expected, down(16)?);
        assert_eq!(expected, down(N)?);
        if ROWS == 64 {
            check_tensor(down(N + 1)?, &expected);
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires the configured GPU"]
    fn iq_tiled_rows_match_pairs_and_tensor_tolerance() -> io::Result<()> {
        check_expert_rows::<13>(false)?;
        check_expert_rows::<16>(false)?;
        check_expert_rows::<64>(true)?;
        #[cfg(feature = "cuda")]
        check_expert_rows::<128>(true)?;
        Ok(())
    }
    fn check_expert_rows<const ROWS: usize>(wmma: bool) -> io::Result<()> {
        const COLS: usize = 768;
        const STRIDE: usize = COLS / 32 * 36;
        const MAX: usize = 1025;
        let mut codes = vec![0u8; STRIDE * MAX];
        for (i, block) in codes.chunks_exact_mut(36).enumerate() {
            block[..4].copy_from_slice(&(0.002f32 * (1 + i % 31) as f32).to_le_bytes());
            for (j, b) in block[4..].iter_mut().enumerate() {
                *b = (i * 53 + j * 19) as u8;
            }
        }
        let input = upload(&codes)?;
        let output = Buffer::new(ROWS * MAX * 4)?;
        let routes = Buffer::new(MAX * size_of::<PrefillUse>())?;
        let scratch = Buffer::new((2 * ROWS + MAX.next_multiple_of(16)) * (COLS / 8) * 12)?;
        for (kind, bytes) in [
            (8, 34),
            (10, 84),
            (16, 66),
            (17, 74),
            (18, 98),
            (19, 50),
            (22, 82),
        ] {
            let elements = if kind == 8 { 32 } else { 256 };
            let mut weights = vec![0u8; ROWS * (COLS / elements) * bytes * 2];
            for (i, block) in weights.chunks_exact_mut(bytes).enumerate() {
                block[..2].copy_from_slice(&0x1800u16.to_le_bytes());
                for (j, b) in block[2..].iter_mut().enumerate() {
                    *b = (i * 73 + j * 31) as u8;
                }
            }
            if kind == 10 {
                for block in weights.chunks_exact_mut(bytes) {
                    block[80..].copy_from_slice(&[19, 20, 17, 19]);
                }
            }
            let matrices = upload(&weights)?;
            for n in [
                3usize, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 16, 17, 19, 20, 21, 24, 25, 32, 33, 40,
                41, 48, 49, 63, 64, 65, 66, 67, 68, 69, 96, 97, 128, 129, 160, 191, 192, 193, 256,
                257, 383, 384, 385, 1024, MAX,
            ] {
                if n > 97 && (!wmma || n > 193 && !matches!(kind, 8 | 16 | 17 | 19 | 22)) {
                    continue;
                }
                let uses = (0..n)
                    .map(|i| PrefillUse {
                        token: ((i + 1) % n) as u32,
                        slot: (n - i - 1) as u32,
                        scale: 0.25 + i as f32 / 10.0,
                    })
                    .collect::<Vec<_>>();
                check("upload test routes", unsafe {
                    ds_gpu_upload(routes.address, uses.as_ptr().cast(), size_of_val(&uses[..]))
                })?;
                for (down, fused) in [(false, true), (false, false), (true, false)] {
                    if n > 128 && !down && (!matches!(kind, 8 | 16 | 17 | 19 | 22) || !fused) {
                        continue;
                    }
                    let launch = |width, wide| -> io::Result<Vec<u32>> {
                        let mut bits = vec![0u32; n * ROWS];
                        unsafe {
                            check(
                                "clear test output",
                                ds_gpu_zero(output.address, output.bytes),
                            )?;
                            for start in (0..n).step_by(width) {
                                // Overlap the last reference tile so its tail also uses WMMA.
                                let i = if wmma && width == 16 && n >= 16 {
                                    start.min(n - 16)
                                } else {
                                    start
                                };
                                check(
                                    "run IQ rows",
                                    ds_gpu_prefill_expert_q8(
                                        kind,
                                        matrices.address,
                                        if fused {
                                            matrices.at(weights.len() / 2)
                                        } else {
                                            std::ptr::null()
                                        },
                                        input.at(if down { i * STRIDE } else { 0 }),
                                        output.at(if down { 0 } else { i * ROWS * 4 }),
                                        routes.at(i * size_of::<PrefillUse>()),
                                        ROWS as u32,
                                        COLS as u32,
                                        width.min(n - i) as u32,
                                        down,
                                        scratch.address,
                                        scratch.bytes,
                                        wmma,
                                        width == n,
                                        wide,
                                    ),
                                )?;
                            }
                            check(
                                "read IQ rows",
                                ds_gpu_download(
                                    bits.as_mut_ptr().cast(),
                                    output.address,
                                    size_of_val(&bits[..]),
                                ),
                            )?;
                        }
                        Ok(bits)
                    };
                    let run = |width| launch(width, wmma);
                    let expected = run(2)?;
                    if cfg!(feature = "hip")
                        && wmma
                        && fused
                        && n > 128
                        && matches!(kind, 16 | 17 | 19 | 22)
                    {
                        assert_eq!(
                            launch(n, false)?,
                            expected,
                            "ordered gate kind={kind} n={n}"
                        );
                    }
                    if n == 3 {
                        assert_eq!(
                            expected,
                            run(1)?,
                            "pair kind={kind} down={down} fused={fused}"
                        );
                    }
                    assert!(expected.iter().any(|&b| b != 0));
                    let got = run(n)?;
                    if wmma
                        && kind != 10
                        && (cfg!(feature = "hip")
                            || matches!(kind, 8 | 16 | 19) && (fused || down) && n >= 16)
                    {
                        if down && n > 128 && matches!(kind, 17 | 22) {
                            assert_eq!(got, expected, "ordered down kind={kind} n={n}");
                        } else if down && n >= 32 {
                            assert_eq!(got, run(16)?, "tiled down kind={kind} n={n}");
                        }
                        if fused && n > 16 && (n <= 48 || !matches!(kind, 17 | 22)) {
                            assert_eq!(got, run(16)?, "tiled gate/up kind={kind} n={n}");
                        }
                        let mut diff = 0f64;
                        let mut norm = 0f64;
                        for (a, b) in got.into_iter().zip(expected) {
                            let x = f32::from_bits(a) as f64;
                            let y = f32::from_bits(b) as f64;
                            diff += (x - y).powi(2);
                            norm += y * y;
                        }
                        assert!(
                            diff < norm * 1e-9,
                            "kind={kind} n={n} down={down} fused={fused} relative L2={}",
                            (diff / norm).sqrt()
                        );
                    } else {
                        assert_eq!(got, expected, "kind={kind} n={n} down={down} fused={fused}");
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires the configured GPU"]
    fn skipped_slots_never_reuse_old_contributions() -> io::Result<()> {
        check_skipped_slots(2, 3, 0b011101)?;
        check_skipped_slots(6, 7, 0x155_5555_5555)?;
        check_skipped_slots(8, 8, 0x8101_0307_0f1f_3f7f)
    }

    fn check_skipped_slots(tokens: usize, routes: usize, active: u64) -> io::Result<()> {
        let old = vec![f32::NAN; 2 * tokens * routes];
        let bytes = size_of_val(old.as_slice());
        let parts = Buffer::new(bytes)?;
        let output = Buffer::new(2 * tokens * size_of::<f32>())?;
        let mut result = vec![0.0f32; 2 * tokens];
        let mut expected = vec![0.0f32; 2 * tokens];
        unsafe {
            check(
                "upload previous batch",
                ds_gpu_upload(parts.address, old.as_ptr().cast(), bytes),
            )?;
            for slot in 0..tokens * routes {
                if active & (1u64 << slot) == 0 {
                    continue;
                }
                let pair = [slot as f32 + 1., -0.13 * slot as f32];
                for i in 0..2 {
                    expected[2 * (slot / routes) + i] += pair[i];
                }
                check(
                    "upload active slot",
                    ds_gpu_upload(
                        parts.at(slot * size_of_val(&pair)),
                        pair.as_ptr().cast(),
                        size_of_val(&pair),
                    ),
                )?;
            }
            #[cfg(feature = "cuda")]
            {
                check(
                    "mask pruned slots",
                    ds_gpu_sum_short_routes(
                        output.address,
                        parts.address,
                        2,
                        tokens as u32,
                        routes as u32,
                        active,
                    ),
                )?;
                check(
                    "read masked slots",
                    ds_gpu_download(result.as_mut_ptr().cast(), output.address, output.bytes),
                )?;
                assert_eq!(result, expected);
            }
            for slot in 0..tokens * routes {
                if active & (1u64 << slot) == 0 {
                    let size = size_of::<[f32; 2]>();
                    check(
                        "clear missing slot",
                        ds_gpu_zero(parts.at(slot * size), size),
                    )?;
                }
            }
            check(
                "sum pruned slots",
                ds_gpu_sum_prefill_experts(
                    output.address,
                    parts.address,
                    std::ptr::null(),
                    2,
                    tokens as u32,
                    routes as u32,
                ),
            )?;
            check(
                "read pruned slots",
                ds_gpu_download(result.as_mut_ptr().cast(), output.address, output.bytes),
            )?;
        }
        assert_eq!(result, expected);
        Ok(())
    }
}

unsafe extern "C" {
    fn ds_gpu_index_projection(
        kind: u32,
        weights: *const c_void,
        input: *const c_void,
        output: *mut c_void,
        rows: u32,
        columns: u32,
        batch: u32,
    ) -> i32;
    pub(super) fn ds_gpu_index_scores(
        keys: *const c_void,
        q: *const c_void,
        w: *const c_void,
        output: *mut c_void,
        rows: u32,
        batch: u32,
        half: bool,
        wmma: bool,
        blocks: *const c_void,
        visible: u32,
    ) -> i32;
}

#[derive(Clone, Copy)]
pub(crate) enum IndexLow<'a> {
    Host(&'a [f32]),
    #[cfg(feature = "hip")]
    Resident {
        name: &'a str,
        layer: usize,
        epsilon: f32,
    },
}

#[cfg(feature = "hip")]
unsafe extern "C" {
    fn ds_gpu_index_rms(
        values: *mut c_void,
        weights: *const c_void,
        width: u32,
        epsilon: f32,
        tokens: u32,
    ) -> i32;
}

pub(crate) enum IndexInput<'a> {
    Host(&'a [f32]),
    Residual(Range<usize>),
}

impl PackedMatvec {
    // Reuse MoE scratch until scoring finishes. Phase data first occupies
    // the query input buffer, then the 32 per-head weights replace it.
    fn rotate_index_queries(&mut self, phases: &[[[f32; 2]; 32]]) -> io::Result<()> {
        unsafe extern "C" {
            fn ds_gpu_rotate_index_queries(
                queries: *mut c_void,
                phases: *const c_void,
                n: u32,
            ) -> i32;
        }
        let scratch = self
            .prefill
            .as_ref()
            .ok_or_else(|| io::Error::other("missing index scratch"))?;
        scratch.input.require("index phases", size_of_val(phases))?;
        scratch
            .output
            .require("projected index queries", phases.len() * 4096 * 4)?;
        let (src, dst) = (scratch.input.address, scratch.output.address);
        #[cfg(feature = "hip")]
        if (1..=6).contains(&phases.len()) {
            unsafe extern "C" {
                fn ds_gpu_rotate_short_index(
                    queries: *mut c_void,
                    phases: *const f32,
                    n: u32,
                ) -> i32;
            }
            return self.launch("rotate short index queries", |_| unsafe {
                ds_gpu_rotate_short_index(dst, phases.as_ptr().cast(), phases.len() as u32)
            });
        }
        self.upload_activation(src, phases.as_flattened().as_flattened())?;
        self.launch("rotate index queries", |_| unsafe {
            ds_gpu_rotate_index_queries(dst, src, phases.len() as u32)
        })
    }

    pub(super) fn project_index_queries(
        &mut self,
        model: &Gguf,
        names: [&str; 2],
        inputs: Range<usize>,
        low: IndexLow<'_>,
        phases: &[[[f32; 2]; 32]],
    ) -> io::Result<bool> {
        let n = inputs.len();
        let Some(scratch) = &self.prefill else {
            return Ok(false);
        };
        if n == 0
            || n > scratch.tokens
            || inputs.end > self.residual_rows()
            || phases.len() != n
            || scratch.dim < 4096
        {
            return Ok(false);
        }
        let width = match low {
            IndexLow::Host(v) if !v.is_empty() && v.len().is_multiple_of(n) => v.len() / n,
            IndexLow::Host(_) => return Ok(false),
            #[cfg(feature = "hip")]
            IndexLow::Resident { .. } => 1280,
        };
        let dim = self.residual_width();
        for (name, cols, rows) in [(names[0], width, 4096), (names[1], dim, 32)] {
            let kind = model.tensor(name)?.kind;
            if !self.supports_index_projection(kind, cols, rows) {
                return Ok(false);
            }
        }
        scratch.input.require("low-rank queries", n * width * 4)?;
        scratch.input.require("index weights", n * 32 * 4)?;
        scratch.output.require("index queries", n * 4096 * 4)?;
        let (temp, q) = (scratch.input.address, scratch.output.address);
        let hidden = self.residual_hidden(inputs.start);
        match low {
            IndexLow::Host(v) => self.upload_activation(temp, v)?,
            #[cfg(feature = "hip")]
            IndexLow::Resident {
                name,
                layer,
                epsilon,
            } => {
                let Some(norms) = &self.query_norms else {
                    return Ok(false);
                };
                if norms.width != width
                    || dim != 5120
                    || n > 6
                    || !self.supports_index_projection(model.tensor(name)?.kind, dim, width)
                {
                    return Ok(false);
                }
                norms
                    .weights
                    .require("query norm weights", (layer + 1) * width * 4)?;
                let norm = norms.weights.at(layer * width * 4);
                self.launch_index_projection(model, name, (dim, width, n), hidden, temp)?;
                self.launch("normalize index queries", |_| unsafe {
                    ds_gpu_index_rms(temp, norm, width as u32, epsilon, n as u32)
                })?;
            }
        }
        self.launch_index_projection(model, names[0], (width, 4096, n), temp, q)?;
        self.rotate_index_queries(phases)?;
        self.launch_index_projection(model, names[1], (dim, 32, n), hidden, temp)?;
        Ok(true)
    }

    fn supports_index_projection(&self, kind: TensorType, columns: usize, rows: usize) -> bool {
        (matches!(kind, TensorType::Bf16 | TensorType::Q6K | TensorType::Q8_0)
            || (kind == TensorType::Q5K && (columns, rows) == (5120, 1280)))
            && !self.uses_wave32(kind, columns as u32, rows as u32)
    }

    pub(super) fn launch_index_projection(
        &mut self,
        model: &Gguf,
        name: &str,
        shape: (usize, usize, usize),
        src: *const c_void,
        dst: *mut c_void,
    ) -> io::Result<()> {
        let (columns, rows, n) = shape;
        let info = model.tensor(name)?;
        let bytes = matrix_bytes(info, columns, rows)?;
        let weights = self.weight_address(model, name, 0, bytes, info.row_bytes, false)?;
        self.launch("index projections", |_| unsafe {
            ds_gpu_index_projection(
                info.kind as u32,
                weights,
                src,
                dst,
                rows as u32,
                columns as u32,
                n as u32,
            )
        })
    }

    // Before MoE starts, its input and contribution buffers are free for index queries.
    pub(crate) fn index_projection(
        &mut self,
        model: &Gguf,
        name: &str,
        input: IndexInput<'_>,
        columns: usize,
        rows: usize,
    ) -> io::Result<Vec<f32>> {
        let info = model.tensor(name)?;
        let n = match &input {
            IndexInput::Host(values) if columns > 0 && values.len().is_multiple_of(columns) => {
                values.len() / columns
            }
            IndexInput::Residual(range)
                if !range.is_empty()
                    && range.end <= self.residual_rows()
                    && columns == self.residual_width() =>
            {
                range.len()
            }
            _ => return Err(io::Error::other("invalid index projection input")),
        };
        let scratch = self
            .prefill
            .as_ref()
            .ok_or_else(|| io::Error::other("missing index projection scratch"))?;
        if n == 0 || n > scratch.tokens || rows > scratch.dim {
            return Err(io::Error::other("invalid index projection batch"));
        }
        let mut result = vec![0.; rows * n];
        if !self.supports_index_projection(info.kind, columns, rows) {
            // Preserve the original per-row projection for unsupported formats.
            let mut host;
            let values = match input {
                IndexInput::Host(values) => values,
                IndexInput::Residual(range) => {
                    host = vec![0.; n * columns];
                    self.read_residual_hidden(range.start, &mut host)?;
                    &host
                }
            };
            for (x, y) in values
                .chunks_exact(columns)
                .zip(result.chunks_exact_mut(rows))
            {
                self.rows(model, name, 0, x, y)?;
            }
            return Ok(result);
        }
        let src = match &input {
            IndexInput::Host(values) => {
                scratch.input.require("index input", size_of_val(*values))?;
                scratch.input.address
            }
            IndexInput::Residual(range) => self.residual_hidden(range.start),
        };
        let dst = scratch.output.address;
        if let IndexInput::Host(values) = input {
            self.upload_activation(src, values)?;
        }
        self.launch_index_projection(model, name, (columns, rows, n), src, dst)?;
        self.download_bytes(
            dst,
            result.as_mut_ptr().cast(),
            size_of_val(result.as_slice()),
        )?;
        Ok(result)
    }

    pub(super) fn score_index_queries(
        &mut self,
        keys: *const c_void,
        q: &[f32],
        w: &[f32],
        scores: &mut [f32],
        plan: super::IndexRows<'_>,
        half: bool,
    ) -> io::Result<()> {
        let n = q.len() / 4096;
        let scratch = self
            .prefill
            .as_ref()
            .ok_or_else(|| io::Error::other("missing index score scratch"))?;
        if n == 0 || q.len() != n * 4096 || w.len() != n * 32 || scores.len() != n * plan.count(n) {
            return Err(io::Error::other("invalid batched index scores"));
        }
        scratch.output.require("index queries", size_of_val(q))?;
        scratch.input.require("index weights", size_of_val(w))?;
        let query = scratch.output.address;
        let weights = scratch.input.address;
        self.upload_activation(query, q)?;
        self.upload_activation(weights, w)?;
        self.score_device_index(keys, scores, plan, half, n)
    }

    pub(super) fn score_device_index(
        &mut self,
        keys: *const c_void,
        scores: &mut [f32],
        plan: super::IndexRows<'_>,
        half: bool,
        n: usize,
    ) -> io::Result<()> {
        let rows = plan.count(n);
        if rows == 0 || scores.len() != rows * n {
            return Err(io::Error::other("invalid index score layout"));
        }
        let scratch = self
            .prefill
            .as_ref()
            .ok_or_else(|| io::Error::other("missing index scratch"))?;
        let (query, weights) = (scratch.output.address, scratch.input.address);
        let dst = scratch.contributions.address;
        let batch = (scratch.index_scratch_bytes() / size_of::<f32>()) / rows;
        if batch == 0 {
            return Err(io::Error::other("index scores exceed scratch"));
        }
        // Projection is complete. Store the block map after the 32 weights per query.
        let offset = n * 32 * size_of::<f32>();
        let map = plan.upload(
            self,
            n,
            scratch.input.at(offset),
            scratch.input.bytes - offset,
        )?;
        for (i, chunk) in scores.chunks_mut(batch * rows).enumerate() {
            let first = i * batch * size_of::<f32>();
            let queries = chunk.len() / rows;
            let (blocks, visible) = if map.is_null() {
                (map, 0)
            } else {
                (
                    map.wrapping_byte_add(i * batch * (rows / 8) * size_of::<u32>()),
                    (plan.visible - n + i * batch + queries) as u32,
                )
            };
            self.launch("batched index scores", |gpu| unsafe {
                ds_gpu_index_scores(
                    keys,
                    query.wrapping_byte_add(first * 4096),
                    weights.wrapping_byte_add(first * 32),
                    dst,
                    rows as u32,
                    queries as u32,
                    half,
                    gpu.wmma_index || (cfg!(feature = "cuda") && gpu.k_tensor_prefill),
                    blocks,
                    visible,
                )
            })?;
            self.download_bytes(dst, chunk.as_mut_ptr().cast(), size_of_val(chunk))?;
        }
        Ok(())
    }
}
