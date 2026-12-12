use std::{ffi::c_void, io, ops::Range, time::Instant};

use crate::{
    gguf::{Gguf, TensorType},
    profile::elapsed_ns,
};

use super::{
    Buffer, Claim, Expert, MAX_EXPERT_BATCH, PackedMatvec, check, ds_gpu_upload, matrix_bytes,
};

#[derive(Clone, Copy)]
#[repr(C)]
pub(crate) struct PrefillUse {
    pub(crate) token: u32,
    pub(crate) slot: u32,
    pub(crate) scale: f32,
}

pub(crate) struct PrefillExpert<'a> {
    pub(crate) expert: Expert<'a>,
    pub(crate) uses: Range<usize>,
}

pub(crate) enum ExpertInputs<'a> {
    Host(&'a [f32]),
    /// Rows still in the activation buffer from the router.
    Routed(usize),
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

pub(super) struct PrefillScratch {
    slots: Buffer,
    scales: Buffer,
    input: Buffer,
    gate: Buffer,
    up: Buffer,
    contributions: Buffer,
    output: Buffer,
    tokens: usize,
    dim: usize,
    width: usize,
    routes: usize,
    q8: Option<ExpertQ8Scratch>,
}

struct ExpertQ8Scratch {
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
            input: allocate(dim)?,
            hidden: allocate(width)?,
        })
    }

    fn bytes(&self) -> usize {
        self.input.bytes + self.hidden.bytes
    }
}

fn supports_q8_expert(kind: TensorType) -> bool {
    use TensorType::{Iq1S, Iq2S, Iq2Xs, Iq2Xxs, Iq3Xxs, Q2K, Q4K, Q8_0};
    matches!(
        kind,
        Iq1S | Iq2S | Iq2Xs | Iq2Xxs | Iq3Xxs | Q2K | Q4K | Q8_0
    )
}

#[derive(Clone, Copy)]
struct WorkBuffers {
    input: *const c_void,
    gate: *mut c_void,
    up: *mut c_void,
    contributions: *mut c_void,
    uses: *const c_void,
    dim: usize,
    width: usize,
    q8: Option<[*mut c_void; 2]>,
}

impl PrefillScratch {
    pub(super) fn profile_capacity(&self) -> usize {
        // At most four launches per expert, plus Q8 packing of input and hidden rows.
        self.tokens * self.routes * (4 + usize::from(self.q8.is_some())) + 2
    }
}

enum SharedExpertEdit<F> {
    Host(F),
    Device(f32),
}

impl PackedMatvec {
    pub(crate) fn reserve_prefill(
        &mut self,
        tokens: usize,
        dim: usize,
        q8: bool,
    ) -> io::Result<()> {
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
            slots: Buffer::new(tokens * routes * size_of::<PrefillUse>())?,
            scales: Buffer::new(tokens * routes * size_of::<f32>())?,
            input: Buffer::new(token_values)?,
            gate: Buffer::new(hidden)?,
            up: Buffer::new(hidden)?,
            contributions: Buffer::new(token_values * routes)?,
            output: Buffer::new(token_values)?,
            tokens,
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

    pub(crate) fn prefill_capacity(&self) -> usize {
        self.prefill.as_ref().map_or(0, |batch| batch.tokens)
    }

    pub(crate) fn prefill_bytes(&self) -> usize {
        self.prefill.as_ref().map_or(0, |batch| {
            batch.slots.bytes
                + batch.scales.bytes
                + batch.input.bytes
                + batch.gate.bytes
                + batch.up.bytes
                + batch.contributions.bytes
                + batch.output.bytes
                + batch.q8.as_ref().map_or(0, ExpertQ8Scratch::bytes)
        })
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
        edit_shared: Option<impl Fn(&mut [f32])>,
        output_scales: Option<&[f32]>,
    ) -> io::Result<Vec<f32>> {
        let (out, count) = self.enqueue_prefill_experts(
            model,
            inputs,
            uses,
            experts,
            edit_shared.map(SharedExpertEdit::Host),
            output_scales,
        )?;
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
        (rows, verification): (usize, bool),
        part: usize,
        uses: &[PrefillUse],
        experts: &[PrefillExpert<'_>],
        shared_strength: f32,
    ) -> io::Result<()> {
        let (out, _) = self.enqueue_prefill_experts(
            model,
            ExpertInputs::Residual { rows, verification },
            uses,
            experts,
            Some(SharedExpertEdit::<fn(&mut [f32])>::Device(shared_strength)),
            None,
        )?;
        self.expand_residual(0, rows, part, out)
    }

    fn enqueue_prefill_experts(
        &mut self,
        model: &Gguf,
        inputs: ExpertInputs<'_>,
        uses: &[PrefillUse],
        experts: &[PrefillExpert<'_>],
        edit_shared: Option<SharedExpertEdit<impl Fn(&mut [f32])>>,
        output_scales: Option<&[f32]>,
    ) -> io::Result<(*mut c_void, usize)> {
        let batch = self
            .prefill
            .as_ref()
            .ok_or_else(|| io::Error::other("prefill scratch is not reserved"))?;
        let (input, n) = match inputs {
            ExpertInputs::Host(values) if values.len().is_multiple_of(batch.dim) => {
                (batch.input.address, values.len() / batch.dim)
            }
            ExpertInputs::Routed(rows) => {
                self.input
                    .require("routed expert input", rows * batch.dim * size_of::<f32>())?;
                (self.input.address, rows)
            }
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
        let buffers = WorkBuffers {
            input,
            gate: batch.gate.address,
            up: batch.up.address,
            contributions: batch.contributions.address,
            uses: batch.slots.address,
            dim: batch.dim,
            width: batch.width,
            q8: batch
                .q8
                .as_ref()
                .map(|q8| [q8.input.address, q8.hidden.address]),
        };
        let dim = batch.dim;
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
        if let ExpertInputs::Host(values) = inputs {
            self.upload_activation(input, values)?;
        }
        let started = self.profile.is_some().then(Instant::now);
        check("upload prefill routing", unsafe {
            ds_gpu_upload(
                buffers.uses.cast_mut(),
                uses.as_ptr().cast(),
                size_of_val(uses),
            )
        })?;
        if let (Some(profile), Some(started)) = (&mut self.profile, started) {
            profile.stats.activation_upload_bytes += size_of_val(uses);
            profile.stats.activation_upload_ns += elapsed_ns(started);
        }
        if let Some([input, _]) = buffers.q8 {
            // Send the routing table before scheduling quantization so its
            // synchronous upload does not stall the compute stream.
            self.pack_expert_q8(buffers.input, input, dim, n as u32)?;
        }

        // Each expert writes its own slots. Execution order can change while
        // the final sum still follows each token's router order.
        let recent = self.routed.as_mut().is_some_and(|cache| {
            cache.record_window(experts.iter().filter_map(|work| work.expert.routed))
        });
        let order = if recent || self.resident_experts_first_bytes() != 0 {
            let verification = matches!(
                inputs,
                ExpertInputs::Residual {
                    verification: true,
                    ..
                }
            );
            self.prefill_resident_first(experts, verification)
        } else {
            None
        };
        let group_at = |i| order.as_ref().map_or(i, |order| order[i]);
        let batch_q8 = buffers.q8.is_some() && self.resident_expert_batch_bytes() != 0;
        let mut next = 0;
        while next < experts.len() {
            let group = group_at(next);
            if batch_q8 && group != 0 {
                let remaining = (next..experts.len()).map(|i| &experts[group_at(i)]);
                let processed = self.run_resident_q8_batch(model, buffers, uses, remaining, n)?;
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
            let uses = buffers
                .uses
                .cast::<PrefillUse>()
                .wrapping_add(work.uses.start)
                .cast();
            self.run_prefill_expert(model, &work.expert, WorkBuffers { uses, ..buffers }, count)?;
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
        self.launch("sum prefill expert contributions", |_| unsafe {
            ds_gpu_sum_prefill_experts(
                out,
                buffers.contributions,
                scales,
                dim as u32,
                n as u32,
                routes as u32,
            )
        })?;
        if let Some(profile) = &mut self.profile {
            profile.stats.prefill_expert_groups += experts.len() as u64;
            profile.stats.prefill_expert_uses += uses.len() as u64;
        }
        Ok((out, n * dim))
    }

    fn run_resident_q8_batch<'a>(
        &mut self,
        model: &Gguf,
        buffers: WorkBuffers,
        uses: &[PrefillUse],
        mut remaining: impl Iterator<Item = &'a PrefillExpert<'a>>,
        input_tokens: usize,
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
        let loading = !cache.is_resident(layer, id);
        let capacity = if loading {
            if !cfg!(feature = "hip")
                || !self
                    .host_experts
                    .as_ref()
                    .is_some_and(|host| host.backing() == "file")
            {
                return Ok(0);
            }
            capacity.min(cache.claimable_slots(layer))
        } else {
            capacity
        };
        if capacity < 2 {
            return Ok(0);
        }
        let mut groups = [first; MAX_EXPERT_BATCH];
        let (mut count, mut tokens) = (0, 0);
        for work in std::iter::once(first).chain(remaining.take(capacity.saturating_sub(1))) {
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
                        if loading {
                            !resident
                                && self
                                    .host_experts
                                    .as_ref()
                                    .is_some_and(|host| host.contains(route))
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
        }; MAX_EXPERT_BATCH];
        let (mut pair_count, mut hidden_slot) = (0, 0);
        let mut outstanding = [None; MAX_EXPERT_BATCH];
        let mut submitted = 0;
        let result =
            (|| {
                for (index, work) in groups[..count].iter().enumerate() {
                    let (layer, expert) = work.expert.routed.expect("checked expert route");
                    let Some(claim) = self.routed.as_mut().and_then(|cache| {
                        cache.claim_excluding(layer, expert, &outstanding[..index])
                    }) else {
                        if loading {
                            break;
                        }
                        return Err(io::Error::other("Q8 expert has no cache slot"));
                    };
                    if !claim.hit {
                        outstanding[index] = Some(claim);
                    }
                    if claim.hit == loading || claim.sizes != expected {
                        return Err(io::Error::other(
                            "Q8 expert no longer matches its cache slot",
                        ));
                    }
                    self.record_expert_claim(claim);
                    if loading {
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
                if loading {
                    self.upload_file_prefill_batch(&outstanding[..submitted])?;
                }
                self.launch("apply batched resident Q8 gate and up", |_| unsafe {
                    ds_gpu_batched_expert_q8(
                        gate.kind as u32,
                        pairs.as_ptr(),
                        pair_count as u32,
                        input_q8,
                        hidden,
                        width as u32,
                        dim as u32,
                        false,
                    )
                })?;
                self.pack_expert_q8(hidden, hidden_q8, width, hidden_slot)?;
                self.launch("apply batched resident Q8 down", |_| unsafe {
                    ds_gpu_batched_expert_q8(
                        down.kind as u32,
                        pairs.as_ptr(),
                        pair_count as u32,
                        hidden_q8,
                        contributions,
                        dim as u32,
                        width as u32,
                        true,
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
            if loading {
                if submitted > 1 {
                    profile.stats.uploaded_experts_batched += submitted as u64;
                }
            } else {
                profile.stats.resident_experts_batched += submitted as u64;
            }
        }
        Ok(submitted)
    }

    #[cfg(feature = "hip")]
    fn upload_file_prefill_batch(&mut self, claims: &[Option<Claim>]) -> io::Result<()> {
        let host = self.host_experts.as_ref().expect("checked file cache");
        let stream = self
            .pipeline
            .as_ref()
            .and_then(super::pipeline::Pipeline::copy_stream);
        let started = self.profile.is_some().then(Instant::now);
        host.upload_file_batch(claims, stream)?;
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
        let file_batches = self.host_experts.as_ref().filter(|host| {
            verification && self.resident_expert_batch_bytes() != 0 && host.backing() == "file"
        });
        let mut order = (0..experts.len()).collect::<Vec<_>>();
        // Keep the shared expert first and each group's order stable. Grouping
        // file-backed weights removes disk misses from a contiguous DMA batch.
        order.sort_by_key(|&index| {
            let Some(route @ (layer, id)) = experts[index].expert.routed else {
                return 0;
            };
            if cache.is_resident(layer, id) {
                return 0;
            }
            1 + u8::from(file_batches.is_some_and(|host| !host.contains(route)))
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
    ) -> io::Result<()> {
        let claim = expert
            .routed
            .and_then(|(layer, id)| self.routed.as_mut()?.claim(layer, id));
        if let Some(claim) = claim {
            self.record_expert_claim(claim);
        }
        let result = (|| {
            let mut available = claim;
            if let (Some(route), Some(slot)) = (expert.routed, available.as_mut())
                && buffers.q8.is_some()
                && !slot.hit
                && self.upload_host_expert(route, *slot)?
            {
                // The matrices are ready on the compute stream. Complete the
                // original cache claim after their kernels have been enqueued.
                slot.hit = true;
            }
            self.run_prefill_matrices(model, expert.sources, available, buffers, count)
        })();
        if let (Some(claim), Some(cache)) = (claim, &mut self.routed) {
            cache.complete(claim, result.is_ok());
        }
        result
    }

    fn run_prefill_matrices(
        &mut self,
        model: &Gguf,
        sources: [(&str, u64); 3],
        claim: Option<Claim>,
        buffers: WorkBuffers,
        count: usize,
    ) -> io::Result<()> {
        let WorkBuffers {
            input,
            gate,
            up,
            contributions,
            uses,
            dim,
            width,
            q8,
        } = buffers;
        let count = count as u32;
        let fused =
            self.run_prefill_gate_up(model, [sources[0], sources[1]], claim, buffers, count)?;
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
                && supports_q8_expert(kind)
            {
                if down {
                    self.pack_expert_q8(input, hidden_q8, columns, count)?;
                }
                self.launch("apply expert weights to Q8 activations", |_| unsafe {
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
                    )
                })?;
                self.record_q8_expert_products(u64::from(count));
            } else {
                let wave32 = down && self.uses_wave32(kind, columns as u32, rows as u32);
                self.launch("apply expert weights to prefill tokens", |_| unsafe {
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
            self.launch("apply fused gate and up to Q8 activations", |_| unsafe {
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
                )
            })?;
            self.record_q8_expert_products(2 * u64::from(count));
        } else {
            self.launch("apply fused gate and up to prefill tokens", |_| unsafe {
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
                )
            })?;
        }
        if let Some(profile) = &mut self.profile {
            profile.stats.fused_expert_gate_up_calls += 1;
        }
        Ok(true)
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
