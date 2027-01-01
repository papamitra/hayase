//! Matvec for packed GGUF blocks, with fixed staging buffers and optional resident weights.
use crate::gguf::{Gguf, Tensor, TensorType};
pub use crate::profile::GpuProfile;
use crate::profile::elapsed_ns;
use std::collections::HashSet;
use std::ffi::c_void;
use std::io;
use std::sync::Arc;
use std::time::Instant;

mod adaptive_iq;
mod aligned;
mod attention;
#[cfg(feature = "cuda")]
pub(crate) mod compact;
mod cpu_expert;
#[cfg(feature = "cuda")]
mod direct;
#[cfg(feature = "hip")]
mod file_pages;
mod host_experts;
#[cfg(feature = "cuda")]
mod output_q6;
mod pipeline;
mod prefetch;
mod prefill;
mod pressure;
mod resident;
pub(crate) use resident::host_available;
mod residual;
mod routed;
mod sampling;
use attention::DeviceAttention;
pub(crate) use attention::{
    AttentionGeometry, AttentionLayer, AttentionStep, DeviceRotaryPhases, IndexKeys, IndexMap,
    IndexRows,
};
use host_experts::HostExperts;
use pipeline::Pipeline;
use prefetch::{PrefetchedUpload, Prefetcher, ReadyExpert};
use prefill::PrefillScratch;
pub(crate) use prefill::{
    ExpertInputs, IndexInput, IndexLow, PrefillExpert, PrefillUse, SharedExpertEdit,
};
use resident::{ResidentWeights, cache_budget};
#[cfg(feature = "cuda")]
pub(crate) use routed::WarmPolicy;
use routed::{Claim, RoutedWeights};
pub(crate) use routed::{ExpertLayerPlacement, RoutedCacheProfile};
pub(crate) use sampling::Sampler;

#[derive(Clone, Copy, Default)]
pub(crate) struct WeightCacheBudget {
    pub(crate) limit: Option<usize>,
    pub(crate) headroom: Option<usize>,
    #[cfg(feature = "cuda")]
    pub(crate) direct_threads: Option<usize>,
}

unsafe extern "C" {
    fn ds_gpu_alloc(ptr: *mut *mut c_void, bytes: usize) -> i32;
    fn ds_gpu_free(ptr: *mut c_void);
    fn ds_gpu_memory_info(free: *mut usize, total: *mut usize) -> i32;
    fn ds_gpu_host_alloc(ptr: *mut *mut c_void, bytes: usize) -> i32;
    fn ds_gpu_host_free(ptr: *mut c_void);
    fn ds_gpu_upload_async(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
    fn ds_gpu_copy_to_cache(
        dst: *mut c_void,
        src: *const c_void,
        bytes: usize,
        stream: *mut c_void,
        ready: *mut c_void,
    ) -> i32;
    fn ds_gpu_upload_expert(
        source: *const c_void,
        destinations: *const *mut c_void,
        sizes: *const usize,
        stream: *mut c_void,
        events: *const *mut c_void,
    ) -> i32;
    fn ds_gpu_wait_for_weight_copy(ready: *mut c_void) -> i32;
    fn ds_gpu_stream_create(stream: *mut *mut c_void) -> i32;
    fn ds_gpu_stream_sync(stream: *mut c_void) -> i32;
    fn ds_gpu_stream_destroy(stream: *mut c_void);
    fn ds_gpu_event_wait(event: *mut c_void) -> i32;
    fn ds_gpu_event_query(event: *mut c_void, ready: *mut bool) -> i32;
    fn ds_gpu_default_stream_wait() -> i32;
    fn ds_gpu_upload(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
    fn ds_gpu_download(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
    fn ds_gpu_event_create(ptr: *mut *mut c_void) -> i32;
    fn ds_gpu_event_destroy(event: *mut c_void);
    fn ds_gpu_event_record(event: *mut c_void) -> i32;
    fn ds_gpu_event_elapsed(ms: *mut f32, start: *mut c_void, stop: *mut c_void) -> i32;
    fn ds_gpu_unpack_rows(
        kind: u32,
        weights: *const c_void,
        output: *mut c_void,
        columns: u32,
        rows: u32,
    ) -> i32;
    fn ds_gpu_matvec(
        kind: u32,
        weights: *const c_void,
        input: *const c_void,
        output: *mut c_void,
        rows: u32,
        columns: u32,
    ) -> i32;
    fn ds_gpu_batched_bf16_matvec(
        weights: *const c_void,
        input: *const c_void,
        output: *mut c_void,
        rows: u32,
        columns: u32,
        batch: u32,
    ) -> i32;
    fn ds_gpu_matvec_accumulate(
        kind: u32,
        weights: *const c_void,
        input: *const c_void,
        output: *mut c_void,
        rows: u32,
        columns: u32,
    ) -> i32;
    fn ds_gpu_paired_matvec(
        kind: u32,
        first_weights: *const c_void,
        second_weights: *const c_void,
        input: *const c_void,
        first_output: *mut c_void,
        second_output: *mut c_void,
        first_rows: u32,
        second_rows: u32,
        columns: u32,
    ) -> i32;
    fn ds_gpu_grouped_matvec(
        kind: u32,
        weights: *const c_void,
        input: *const c_void,
        output: *mut c_void,
        rows_per_group: u32,
        columns: u32,
        groups: u32,
        wave32: bool,
    ) -> i32;
    fn ds_gpu_pack_dense_q8(input: *const c_void, packed: *mut c_void, columns: u32) -> i32;
    fn ds_gpu_grouped_dense_q8(
        kind: u32,
        weights: *const c_void,
        packed: *const c_void,
        output: *mut c_void,
        rows: u32,
        columns: u32,
        groups: u32,
    ) -> i32;
    fn ds_gpu_shared_dense_q8(
        kind: u32,
        weights: *const c_void,
        packed: *const c_void,
        output: *mut c_void,
        rows: u32,
        columns: u32,
        groups: u32,
    ) -> i32;
    fn ds_gpu_rms_pack_dense_q8(
        values: *mut c_void,
        weights: *const c_void,
        width: u32,
        epsilon: f32,
        packed: *mut c_void,
    ) -> i32;
    fn ds_gpu_two_input_dense_q8(
        kind: u32,
        weights: *const c_void,
        packed: *const c_void,
        first: *mut c_void,
        second: *mut c_void,
        rows: u32,
        columns: u32,
        groups: u32,
    ) -> i32;
    fn ds_gpu_dense_q8_pair(
        kind: u32,
        first_weights: *const c_void,
        second_weights: *const c_void,
        packed: *const c_void,
        first: *mut c_void,
        second: *mut c_void,
        first_rows: u32,
        second_rows: u32,
        columns: u32,
    ) -> i32;
    fn ds_gpu_rms_norm(
        values: *mut c_void,
        weights: *const c_void,
        width: u32,
        epsilon: f32,
    ) -> i32;
    fn ds_gpu_gated_activation(gate: *mut c_void, up: *const c_void, width: u32, scale: f32)
    -> i32;
    fn ds_gpu_fused_expert_gate_up(
        kind: u32,
        gate: *const c_void,
        up: *const c_void,
        input: *const c_void,
        hidden: *mut c_void,
        rows: u32,
        columns: u32,
        scale: f32,
    ) -> i32;
    fn ds_gpu_batched_expert_gate_up(
        kind: u32,
        items: *const ResidentExpert,
        count: u32,
        input: *const c_void,
        hidden: *mut c_void,
        rows: u32,
        columns: u32,
    ) -> i32;
    fn ds_gpu_batched_expert_down(
        kind: u32,
        items: *const ResidentExpert,
        count: u32,
        hidden: *const c_void,
        output: *mut c_void,
        rows: u32,
        columns: u32,
        wave32: bool,
    ) -> i32;
    fn ds_gpu_sum_routed_outputs(
        output: *mut c_void,
        routed: *const c_void,
        rows: u32,
        experts: u32,
    ) -> i32;
    #[cfg(feature = "hip")]
    fn ds_gpu_inline_f16_256(
        weights: *const c_void,
        input: *const f32,
        output: *mut c_void,
        rows: u32,
    ) -> i32;
    fn ds_gpu_greedy_workspace_bytes() -> usize;
    fn ds_gpu_greedy_pick(
        logits: *const c_void,
        bias: *const c_void,
        workspace: *mut c_void,
        count: u32,
        batch: u32,
    ) -> i32;
    fn ds_gpu_router_topk(
        logits: *const c_void,
        bias: *const c_void,
        choices: *mut c_void,
        count: u32,
        top: u32,
    ) -> i32;
    #[cfg(feature = "hip")]
    fn ds_gpu_route_pair(
        pair: AqlPair,
        weights: *const c_void,
        input: *const c_void,
        logits: *mut c_void,
        bias: *const c_void,
        choices: *mut c_void,
        bf16: bool,
    ) -> i32;
    fn ds_gpu_router_topk_batch(
        logits: *const c_void,
        bias: *const c_void,
        choices: *mut c_void,
        count: u32,
        top: u32,
        tokens: u32,
    ) -> i32;
    fn ds_gpu_f32_matvec_batch(
        weights: *const c_void,
        input: *const c_void,
        output: *mut c_void,
        columns: u32,
        rows: u32,
        tokens: u32,
    ) -> i32;
}

#[cfg(feature = "hip")]
unsafe extern "C" {
    fn ds_gpu_wave32_supported() -> bool;
    fn ds_gpu_matvec_wave32(
        kind: u32,
        weights: *const c_void,
        input: *const c_void,
        output: *mut c_void,
        rows: u32,
        columns: u32,
        accumulate: bool,
    ) -> i32;
}

fn check(operation: &str, status: i32) -> io::Result<()> {
    if status == 0 {
        Ok(())
    } else {
        Err(io::Error::other(format!(
            "{operation}: GPU runtime error {status}"
        )))
    }
}

fn matrix_bytes(info: &Tensor, columns: usize, rows: usize) -> io::Result<usize> {
    if columns as u64 != info.dimensions[0] || rows == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "invalid matvec geometry",
        ));
    }
    info.row_bytes
        .checked_mul(rows as u64)
        .and_then(|bytes| usize::try_from(bytes).ok())
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "matvec size overflow"))
}

struct Buffer {
    address: *mut c_void,
    bytes: usize,
}

impl Buffer {
    fn new(bytes: usize) -> io::Result<Self> {
        let mut buffer = Self {
            address: std::ptr::null_mut(),
            bytes,
        };
        let status = unsafe { ds_gpu_alloc(&mut buffer.address, bytes) };
        if status == -1 {
            return Err(io::Error::new(
                io::ErrorKind::OutOfMemory,
                format!("could not allocate {bytes} GPU bytes"),
            ));
        }
        check("allocate GPU buffer", status)?;
        Ok(buffer)
    }

    fn at(&self, offset: usize) -> *mut c_void {
        self.address.cast::<u8>().wrapping_add(offset).cast()
    }

    fn require(&self, name: &str, bytes: usize) -> io::Result<()> {
        if bytes > self.bytes {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "GPU {name} needs {bytes} bytes; reserved {} bytes",
                    self.bytes
                ),
            ));
        }
        Ok(())
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        if !self.address.is_null() {
            unsafe { ds_gpu_free(self.address) };
        }
    }
}

struct Event(*mut c_void);

impl Event {
    fn new() -> io::Result<Self> {
        let mut address = std::ptr::null_mut();
        check("create GPU profiling event", unsafe {
            ds_gpu_event_create(&mut address)
        })?;
        Ok(Self(address))
    }

    fn record(&self) -> io::Result<()> {
        check("record GPU profiling event", unsafe {
            ds_gpu_event_record(self.0)
        })
    }
}

impl Drop for Event {
    fn drop(&mut self) {
        unsafe { ds_gpu_event_destroy(self.0) }
    }
}

struct Profiling {
    kernels: Vec<(Event, Event, &'static str)>,
    stats: GpuProfile,
    // Keep this across steps and requests, just like the weight cache.
    cold_routes: HashSet<(usize, usize)>,
    #[cfg(feature = "hip")]
    split_gate: Option<usize>,
    pending: usize,
}

struct ExpertScratch {
    gate: Buffer,
    up: Buffer,
    width: usize,
    group_size: usize,
    routed_outputs: Option<Buffer>,
    resident_batch: Option<ResidentBatch>,
}

// At most six distinct host transfers per submission.
const MAX_EXPERT_BATCH: usize = 6;
// Match MaxQ8Pairs. The HIP verification batch can cover four tokens
// with six routes each. CUDA can cover all six positions.
const MAX_Q8_BATCH: usize = if cfg!(feature = "cuda") { 36 } else { 24 };
// Matches the short HIP projection specializations and LogitReduction::tokens.
pub(crate) const MAX_OUTPUT_WINDOW: usize = 6;

#[derive(Clone, Copy)]
#[repr(C)]
struct ResidentExpert {
    gate: *const c_void,
    up: *const c_void,
    down: *const c_void,
    scale: f32,
}

struct ResidentBatch {
    hidden: Buffer,
    outputs: Buffer,
    capacity: usize,
}

#[derive(Clone, Copy)]
struct ExpertOutput {
    address: *mut c_void,
    rows: usize,
    accumulate: bool,
}

struct RouterScratch {
    bias: Buffer,
    choices: Buffer,
    top: usize,
}

struct QueryNorms {
    weights: Buffer,
    width: usize,
}

#[derive(Clone, Copy)]
struct ResidentProjection {
    kind: TensorType,
    weights: *const c_void,
    bytes: usize,
    rows: usize,
}

#[derive(Clone, Copy)]
struct GroupedProjection {
    grouped: ResidentProjection,
    dense: ResidentProjection,
    columns: usize,
    groups: usize,
}

#[derive(Clone, Copy)]
struct QueryProjection {
    q_a: ResidentProjection,
    q_b: ResidentProjection,
    kv: ResidentProjection,
    norm: *const c_void,
    rank: usize,
}

pub(crate) struct Wave32Matvec {
    pub(crate) shape: (u32, u32),
    pub(crate) kinds: &'static [TensorType],
}

#[derive(Clone, Copy, Default)]
#[repr(C)]
pub(crate) struct RouterChoice {
    pub id: u32,
    pub logit: f32,
}

/// Storage of a selected route at the time the router ran, for I/O statistics.
pub(crate) enum ExpertStorage {
    Missing,
    #[cfg_attr(feature = "hip", allow(dead_code))]
    Compact,
    Full,
}

pub(crate) enum RouterResult {
    Disabled,
    Ambiguous,
    Selected,
}

#[derive(Clone, Copy)]
pub(crate) enum ActivationRow<'a> {
    Host(&'a [f32]),
    Residual(usize),
}

#[derive(Clone)]
pub struct Expert<'a> {
    pub sources: [(&'a str, u64); 3],
    pub routed: Option<(usize, usize)>,
    pub scale: f32,
}

#[cfg(feature = "hip")]
#[derive(Clone, Copy)]
#[repr(C)]
struct AqlPair {
    device: *mut c_void,
    host: *mut u32,
}

#[cfg(feature = "hip")]
struct PairCounters {
    device: Buffer,
    host: std::cell::Cell<[u32; 6]>,
}

pub struct PackedMatvec {
    #[cfg(feature = "hip")]
    pairs: Option<PairCounters>,
    #[cfg(feature = "hip")]
    gemm: Option<prefill::gemm::Tuning>,
    pub(crate) gemm_calls: usize,
    pub(crate) gemm_trials: usize,
    pub(crate) cpu_expert: bool,
    pub(crate) cpu_routes: usize,
    iq_tier: Option<adaptive_iq::Tier>,
    pub(crate) predictions: usize,
    pub(crate) read_wait_ns: Option<u64>,
    prefetch: Option<Prefetcher>,
    gather: Option<crate::gguf::gather::Gather>,
    cpu_worker_pool: Option<Arc<rayon::ThreadPool>>,
    parallel_weight_reads: bool,
    pipeline: Option<Pipeline>,
    // Drop the pipeline's copy stream before releasing its pinned sources.
    #[cfg(feature = "cuda")]
    direct: Option<direct::DirectReader>,
    #[cfg(feature = "hip")]
    pub(crate) populate_host_pages: bool,
    #[cfg(feature = "hip")]
    direct_shards: Option<Arc<aligned::Shards>>,
    host_experts: Option<HostExperts>,
    staging: Vec<u8>,
    weights: Buffer,
    input: Buffer,
    output: Buffer,
    pub(crate) sampler: Option<Sampler>,
    dense_q8_input: Option<Buffer>,
    q8_attention_output: bool,
    query_q8_input: Option<Buffer>,
    resident: Option<ResidentWeights>,
    routed: Option<RoutedWeights>,
    expert: Option<ExpertScratch>,
    router: Option<RouterScratch>,
    index_rows: Option<Buffer>,
    query_norms: Option<QueryNorms>,
    #[cfg(feature = "cuda")]
    compact: Option<compact::Compact>,
    #[cfg(feature = "cuda")]
    output_q6: Option<output_q6::OutputQ6>,
    attention: Option<DeviceAttention>,
    residual: Option<residual::DeviceResidual>,
    pub(crate) iq_reuse: bool,
    pub(crate) wide_iq_gate: bool,
    pub(crate) wmma_experts: bool,
    pub(crate) wmma_dense: bool,
    pub(crate) k_tensor_prefill: bool,
    pub(crate) wmma_scores: bool,
    pub(crate) wmma_index: bool,
    pub(crate) wmma_attention: bool,
    tiled_attention: bool,
    prefill: Option<PrefillScratch>,
    fused_paired_projections: bool,
    fused_expert_gate_up: bool,
    #[cfg(feature = "hip")]
    fuse_down: bool,
    legacy_expert_q8: bool,
    wave32: &'static [Wave32Matvec],
    profile: Option<Profiling>,
}

impl PackedMatvec {
    /// Reserve the buffers for the lifetime of this backend.
    pub fn new(
        weight_bytes: usize,
        input_columns: usize,
        output_values: usize,
    ) -> io::Result<Self> {
        let float_bytes = |values: usize| {
            values.checked_mul(size_of::<f32>()).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidInput, "GPU buffer size overflow")
            })
        };
        let input_bytes = float_bytes(input_columns)?;
        let output_bytes = float_bytes(output_values)?;
        Ok(Self {
            #[cfg(feature = "hip")]
            pairs: None,
            iq_tier: None,
            predictions: 0,
            read_wait_ns: None,
            prefetch: None,
            gather: None,
            cpu_worker_pool: None,
            #[cfg(feature = "hip")]
            gemm: None,
            gemm_calls: 0,
            gemm_trials: 0,
            cpu_expert: false,
            cpu_routes: 0,
            parallel_weight_reads: false,
            pipeline: None,
            #[cfg(feature = "cuda")]
            direct: None,
            #[cfg(feature = "hip")]
            populate_host_pages: false,
            #[cfg(feature = "hip")]
            direct_shards: None,
            host_experts: None,
            staging: Vec::new(),
            weights: Buffer::new(weight_bytes)?,
            input: Buffer::new(input_bytes)?,
            output: Buffer::new(output_bytes)?,
            sampler: None,
            dense_q8_input: None,
            q8_attention_output: false,
            query_q8_input: None,
            resident: None,
            routed: None,
            expert: None,
            router: None,
            index_rows: None,
            query_norms: None,
            #[cfg(feature = "cuda")]
            compact: None,
            #[cfg(feature = "cuda")]
            output_q6: None,
            attention: None,
            residual: None,
            iq_reuse: false,
            wide_iq_gate: false,
            wmma_experts: false,
            wmma_dense: false,
            k_tensor_prefill: false,
            wmma_scores: false,
            wmma_index: false,
            wmma_attention: false,
            tiled_attention: false,
            prefill: None,
            fused_paired_projections: true,
            fused_expert_gate_up: false,
            #[cfg(feature = "hip")]
            fuse_down: std::env::var_os("HAYASE_FUSE_DOWN").as_deref() == Some("1".as_ref()),
            legacy_expert_q8: false,
            wave32: &[],
            profile: None,
        })
    }

    pub fn staging_buffer_bytes(&self) -> usize {
        self.weights.bytes
            + self.input.bytes
            + self.output.bytes
            + self.dense_q8_bytes()
            + self.query_q8_bytes()
            + self.expert.as_ref().map_or(0, |s| {
                s.gate.bytes + s.up.bytes + s.routed_outputs.as_ref().map_or(0, |b| b.bytes)
            })
            + self.resident_expert_batch_bytes()
            + self.query_norm_bytes()
            + self.attention_cache_bytes()
            + self.residual_bytes()
            + self.tiled_attention_bytes()
            + self.attention_pair_bytes()
            + self.prefill_bytes()
            + self
                .router
                .as_ref()
                .map_or(0, |s| s.bias.bytes + s.choices.bytes)
    }

    pub(crate) fn reserve_dense_q8_input(&mut self, columns: usize) -> io::Result<()> {
        let bytes = columns
            .div_ceil(32)
            .checked_mul(36)
            .ok_or_else(|| io::Error::other("Q8_1 projection buffer size overflow"))?;
        if self.dense_q8_bytes() < bytes {
            self.dense_q8_input = Some(Buffer::new(bytes)?);
        }
        Ok(())
    }

    pub(crate) fn reserve_attention_output_q8(&mut self, columns: usize) -> io::Result<()> {
        self.reserve_dense_q8_input(columns)?;
        self.q8_attention_output = true;
        Ok(())
    }

    pub(crate) fn attention_output_q8_bytes(&self) -> usize {
        if self.q8_attention_output {
            self.dense_q8_bytes()
        } else {
            0
        }
    }

    pub(crate) fn reserve_query_q8_input(&mut self, columns: usize) -> io::Result<()> {
        self.query_q8_input = Some(Buffer::new(columns.div_ceil(32) * 36)?);
        Ok(())
    }

    pub(crate) fn query_q8_bytes(&self) -> usize {
        self.query_q8_input
            .as_ref()
            .map_or(0, |buffer| buffer.bytes)
    }

    pub(crate) fn dense_q8_bytes(&self) -> usize {
        self.dense_q8_input
            .as_ref()
            .map_or(0, |buffer| buffer.bytes)
    }

    pub(crate) fn reserve_query_norms(&mut self, weights: &[f32], width: usize) -> io::Result<()> {
        if self.resident.is_none() {
            return Ok(());
        }
        if width == 0 || weights.is_empty() || !weights.len().is_multiple_of(width) {
            return Err(io::Error::other("invalid query norm geometry"));
        }
        let buffer = Buffer::new(size_of_val(weights))?;
        check("upload query norm weights", unsafe {
            ds_gpu_upload(buffer.address, weights.as_ptr().cast(), buffer.bytes)
        })?;
        self.query_norms = Some(QueryNorms {
            weights: buffer,
            width,
        });
        Ok(())
    }

    pub(crate) fn query_norm_bytes(&self) -> usize {
        self.query_norms
            .as_ref()
            .map_or(0, |norms| norms.weights.bytes)
    }

    pub fn with_expert_scratch(
        mut self,
        width: usize,
        max_matrix_bytes: usize,
        group_size: usize,
    ) -> io::Result<Self> {
        let bytes = width
            .checked_mul(size_of::<f32>())
            .ok_or_else(|| io::Error::other("expert width overflow"))?;
        self.expert = Some(ExpertScratch {
            gate: Buffer::new(bytes)?,
            up: Buffer::new(bytes)?,
            width,
            group_size,
            routed_outputs: None,
            resident_batch: None,
        });
        self.pipeline = Pipeline::reserve(max_matrix_bytes);
        Ok(self)
    }

    pub fn with_weight_cache(
        self,
        model: &Gguf,
        resident: Vec<&str>,
        routed: &[[&str; 3]],
        counts: Option<&[Vec<u32>]>,
        limit: Option<usize>,
    ) -> io::Result<Self> {
        let budget = WeightCacheBudget {
            limit,
            ..Default::default()
        };
        let profile = RoutedCacheProfile {
            counts,
            ..Default::default()
        };
        self.with_weight_cache_rounding(model, resident, routed, profile, budget, |_| false)
    }

    pub(crate) fn with_weight_cache_rounding(
        mut self,
        model: &Gguf,
        resident: Vec<&str>,
        routed: &[[&str; 3]],
        profile: RoutedCacheProfile<'_>,
        budget: WeightCacheBudget,
        round_bf16: impl Fn(&str) -> bool,
    ) -> io::Result<Self> {
        if budget.limit == Some(0) {
            return Ok(self);
        }
        let bytes = cache_budget(budget.headroom)?.min(budget.limit.unwrap_or(usize::MAX));
        #[cfg(feature = "cuda")]
        {
            // Both projection layouts refer to addresses in the current cache.
            self.output_q6 = None;
            self.compact = None;
        }
        self.resident = ResidentWeights::load(model, resident, bytes, round_bf16)?;
        let remaining = bytes.saturating_sub(self.resident_weight_bytes());
        #[cfg(feature = "cuda")]
        if profile.cold_steps.is_some() && budget.direct_threads.is_none() {
            return Err(io::Error::other("compact cold experts need direct preload"));
        }
        let mut cache = RoutedWeights::new(model, routed, profile, remaining)?;
        #[cfg(feature = "cuda")]
        if let Some(threads) = budget.direct_threads {
            self.set_weight_read_threads(threads)?;
            self.enable_direct_expert_reads(model, cache.as_ref())?;
        }
        if let Some(cache) = cache.as_mut() {
            let mut staging = Vec::new();
            #[cfg(feature = "cuda")]
            let mut pending = Vec::new();
            cache.preload(model, routed, profile, |expert, claim| {
                #[cfg(feature = "cuda")]
                if let Some(reader) = &self.direct {
                    // Preload claims use distinct free slots, including across
                    // layer boundaries. Preserve placement and LRU order.
                    pending.push((expert, claim));
                    if pending.len() == reader.capacity() {
                        self.flush_direct_preload(model, &mut pending)?;
                    }
                    return Ok(());
                }
                #[cfg(feature = "cuda")]
                if claim.is_compact() {
                    return Err(io::Error::other(
                        "cold expert blocks require a direct preload",
                    ));
                }
                for (i, (name, first)) in expert.sources.iter().copied().enumerate() {
                    staging.resize(claim.sizes[i], 0);
                    model.read_rows(name, first, &mut staging)?;
                    check("preload expert weights", unsafe {
                        ds_gpu_upload(claim.addresses[i], staging.as_ptr().cast(), staging.len())
                    })?;
                }
                Ok(())
            })?;
            #[cfg(feature = "cuda")]
            if !pending.is_empty() {
                self.flush_direct_preload(model, &mut pending)?;
            }
        }
        self.routed = cache;
        Ok(self)
    }

    pub(crate) fn expert_placement_applied(&self) -> bool {
        self.routed
            .as_ref()
            .is_some_and(RoutedWeights::uses_profile_placement)
    }

    pub(crate) fn rounded_bf16_weights(&self) -> usize {
        self.resident
            .as_ref()
            .map_or(0, ResidentWeights::rounded_bf16_count)
    }

    #[cfg(feature = "hip")]
    pub(crate) fn enable_aql_pairs(&mut self) -> io::Result<()> {
        let initial = [0u32; 6];
        let device = Buffer::new(size_of_val(&initial))?;
        self.upload_values(device.address, &initial)?;
        self.pairs = Some(PairCounters {
            device,
            host: std::cell::Cell::new(initial),
        });
        Ok(())
    }

    // Counters belong to this engine. HIP consumes the host snapshot during
    // launch and only accesses the device buffer asynchronously.
    #[cfg(feature = "hip")]
    fn aql_pair(&self) -> AqlPair {
        match &self.pairs {
            Some(pair) => AqlPair {
                device: pair.device.address,
                host: pair.host.as_ptr().cast(),
            },
            None => AqlPair {
                device: std::ptr::null_mut(),
                host: std::ptr::null_mut(),
            },
        }
    }

    pub(crate) fn reserve_router(&mut self, biases: &[f32], top: usize) -> io::Result<()> {
        if self.expert.is_some() {
            let router = RouterScratch {
                bias: Buffer::new(size_of_val(biases))?,
                choices: Buffer::new(
                    self.residual_rows().max(1) * top * size_of::<RouterChoice>(),
                )?,
                top,
            };
            check("upload router biases", unsafe {
                ds_gpu_upload(
                    router.bias.address,
                    biases.as_ptr().cast(),
                    router.bias.bytes,
                )
            })?;
            self.router = Some(router);
        }
        Ok(())
    }

    pub(crate) fn reserve_router_window(&mut self, rows: usize) -> io::Result<()> {
        if let Some(router) = &mut self.router {
            let needed = rows * router.top * size_of::<RouterChoice>();
            if needed > router.choices.bytes {
                router.choices = Buffer::new(needed)?;
            }
        }
        Ok(())
    }

    pub(crate) fn has_gpu_router(&self) -> bool {
        self.router.is_some()
    }

    pub(crate) fn enable_wave32_matvec(
        &mut self,
        projections: &'static [Wave32Matvec],
    ) -> io::Result<()> {
        if Self::supports_wave32_matvec() {
            self.wave32 = projections;
            return Ok(());
        }
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "wave32 matvec requires HIP on gfx1201",
        ))
    }

    pub(crate) fn supports_wave32_matvec() -> bool {
        #[cfg(feature = "hip")]
        {
            unsafe { ds_gpu_wave32_supported() }
        }
        #[cfg(not(feature = "hip"))]
        {
            false
        }
    }

    pub(crate) fn has_wave32_matvec(&self) -> bool {
        !self.wave32.is_empty()
    }

    pub(crate) fn use_shared_matvec(&mut self) {
        self.wave32 = &[];
    }

    pub fn resident_weight_bytes(&self) -> usize {
        self.resident.as_ref().map_or(0, ResidentWeights::bytes)
    }

    pub fn routed_cache_bytes(&self) -> usize {
        self.routed.as_ref().map_or(0, RoutedWeights::bytes)
    }

    pub(crate) fn routed_cache_slots(&self) -> usize {
        self.routed.as_ref().map_or(0, RoutedWeights::capacity)
    }

    pub fn preloaded_experts(&self) -> usize {
        self.routed.as_ref().map_or(0, RoutedWeights::preloaded)
    }

    pub(crate) fn partial_expert_counts(&self) -> [usize; 2] {
        #[cfg(feature = "cuda")]
        if let Some(cache) = self.routed.as_ref() {
            return cache.partial_counts();
        }
        [0; 2]
    }

    pub(crate) fn pin_preloaded_experts(&mut self, min_per_layer: usize) -> io::Result<()> {
        self.routed
            .as_mut()
            .ok_or_else(|| io::Error::other("missing routed cache"))?
            .pin_preload(min_per_layer)?;
        // Called once after all startup uploads and before submitting any
        // requests. The copy stream must be destroyed before the pinned slots.
        self.pipeline = None;
        #[cfg(feature = "cuda")]
        {
            self.direct = None;
        }
        Ok(())
    }

    pub fn pinned_weight_staging_bytes(&self) -> usize {
        let bytes = self.pipeline.as_ref().map_or(0, Pipeline::bytes);
        #[cfg(feature = "cuda")]
        let bytes = bytes + self.direct.as_ref().map_or(0, direct::DirectReader::bytes);
        bytes
    }

    pub(crate) fn load_host_experts(
        &mut self,
        model: &Gguf,
        names: &[[&str; 3]],
        counts: &[Vec<u32>],
        budget: usize,
        headroom: Option<usize>,
        file_pages: bool,
    ) -> io::Result<()> {
        self.load_host_experts_with_budget(
            model,
            names,
            counts,
            || host_experts::host_cache_budget(budget, headroom),
            file_pages,
        )
    }

    // Recheck available memory on fallback. Tiny test fixtures can supply a
    // fixed budget without depending on the production model's RAM reserve.
    fn load_host_experts_with_budget(
        &mut self,
        model: &Gguf,
        names: &[[&str; 3]],
        counts: &[Vec<u32>],
        budget: impl Fn() -> usize,
        file_pages: bool,
    ) -> io::Result<()> {
        #[cfg(not(feature = "hip"))]
        debug_assert!(!file_pages);
        if let Some(vram) = &self.routed {
            #[cfg(feature = "hip")]
            if file_pages {
                if self.resident_expert_batch_bytes() != 0
                    && let Some(pipeline) = self.pipeline.as_mut().filter(|p| p.has_copy_stream())
                {
                    pipeline.extend_for_file_misses(host_available() / 16);
                }
                match HostExperts::load_file(
                    model,
                    names,
                    counts,
                    vram,
                    budget(),
                    self.populate_host_pages,
                ) {
                    Ok(Some(cache)) => {
                        // The resident-first pass consumes VRAM hits before
                        // refills. Favor retaining expensive hits for that pass.
                        if self.resident_experts_first_bytes() != 0 {
                            self.routed
                                .as_mut()
                                .expect("routed cache")
                                .set_host_cache(&cache);
                        }
                        self.host_experts = Some(cache);
                        return Ok(());
                    }
                    Ok(None) => {}
                    Err(error) => {
                        eprintln!(
                            "GGUF file pages unavailable; using copied host experts: {error}"
                        );
                    }
                }
            }
            let pool = self.cpu_workers().filter(|_| self.parallel_weight_reads);
            self.host_experts = HostExperts::load(
                model,
                names,
                counts,
                vram,
                budget(),
                pool,
                #[cfg(feature = "hip")]
                self.direct_shards.as_deref().map(|shards| {
                    let mirrors = self
                        .prefetch
                        .as_ref()
                        .map_or(&[][..], |p| p.preload_mirrors.as_slice());
                    (shards, mirrors)
                }),
            )?;
            // With direct I/O there is no page cache behind a disk miss.
            // Prefer replacing older experts we can reload from pinned RAM.
            #[cfg(feature = "hip")]
            if self.direct_shards.is_some()
                && let Some(host) = &self.host_experts
            {
                self.routed
                    .as_mut()
                    .expect("routed cache")
                    .set_host_cache(host);
                let wide = self.prefill_capacity() >= prefetch::DIRECT_PREFILL_ROWS;
                if let Some(reader) = self.prefetch.as_mut().filter(|p| p.io_uring) {
                    reader.preload_mirrors.clear();
                    reader.extend_for_dma(host_available() / 16, wide);
                }
            }
        }
        Ok(())
    }

    pub(crate) fn host_expert_cache_bytes(&self) -> usize {
        self.host_experts.as_ref().map_or(0, HostExperts::bytes)
    }

    pub(crate) fn host_expert_cache_backing(&self) -> Option<&'static str> {
        self.host_experts.as_ref().map(HostExperts::backing)
    }

    pub(crate) fn populated_host_bytes(&self) -> usize {
        self.host_experts
            .as_ref()
            .map_or(0, HostExperts::populated_bytes)
    }

    pub(crate) fn preloaded_host_experts(&self) -> usize {
        self.host_experts.as_ref().map_or(0, HostExperts::count)
    }

    pub fn enable_weight_copy_stream(&mut self) -> io::Result<()> {
        if let Some(pipeline) = &mut self.pipeline {
            pipeline.enable_copy_stream()?;
        }
        Ok(())
    }

    pub fn has_weight_copy_stream(&self) -> bool {
        self.pipeline
            .as_ref()
            .is_some_and(Pipeline::has_copy_stream)
    }

    pub(crate) fn enable_expert_read_ahead(&mut self, model: &Gguf) -> io::Result<()> {
        let bytes = self
            .routed
            .as_ref()
            .map_or(0, RoutedWeights::max_expert_bytes);
        if Prefetcher::memory_fits(bytes, host_available() / 16) {
            self.prefetch = Some(Prefetcher::new(
                model.clone_shards()?,
                bytes,
                prefetch::Backend::Threads,
            )?);
        }
        Ok(())
    }

    #[cfg(feature = "hip")]
    pub(crate) fn open_direct_shards(&mut self, model: &Gguf) -> io::Result<()> {
        self.direct_shards = Some(Arc::new(aligned::Shards::open(model)?));
        Ok(())
    }

    #[cfg(feature = "hip")]
    pub(crate) fn enable_io_uring(
        &mut self,
        model: &Gguf,
        mirror: Option<&std::path::Path>,
    ) -> io::Result<()> {
        let bytes = self
            .routed
            .as_ref()
            .map_or(0, RoutedWeights::max_expert_bytes);
        let bytes = if let Some(shards) = self.direct_shards.as_ref().filter(|_| bytes != 0) {
            bytes
                .checked_add(3 * shards.extra)
                .ok_or_else(|| io::Error::other("direct slot overflow"))?
        } else {
            bytes
        };
        if !Prefetcher::memory_fits(bytes, host_available() / 16) {
            return Err(io::Error::other(
                "--io-uring requires a routed cache and space for three expert buffers",
            ));
        }
        let files = model.clone_shards()?;
        let reader = prefetch::uring::Reader::new(&files, mirror, self.direct_shards.clone())?;
        self.prefetch = Some(Prefetcher::new(
            files,
            bytes,
            prefetch::Backend::Ring(Box::new(reader)),
        )?);
        self.gather = crate::gguf::gather::Gather::new().ok();
        Ok(())
    }

    pub(crate) fn set_weight_read_threads(&mut self, threads: usize) -> io::Result<()> {
        if threads > 1 {
            self.set_cpu_workers(threads)?;
        }
        #[cfg(feature = "cuda")]
        {
            // The table reader is independent of direct I/O for routed experts.
            // Keep the worker pool as a fallback on hosts without io_uring.
            if threads == 1 {
                self.gather = None;
            } else if self.gather.is_none() {
                self.gather = crate::gguf::gather::Gather::new().ok();
            }
        }
        self.parallel_weight_reads = threads > 1;
        Ok(())
    }

    pub(crate) fn row_reader(&mut self) -> Option<&mut crate::gguf::gather::Gather> {
        self.gather.as_mut()
    }

    pub(crate) fn reserve_cpu_workers(&mut self) -> io::Result<()> {
        if self.cpu_worker_pool.is_none() {
            self.set_cpu_workers(3)?;
        }
        Ok(())
    }

    fn set_cpu_workers(&mut self, threads: usize) -> io::Result<()> {
        if self
            .cpu_workers()
            .is_none_or(|pool| pool.current_num_threads() != threads)
        {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .thread_name(|id| format!("hayase-worker-{id}"))
                .build()
                .map_err(io::Error::other)?;
            self.cpu_worker_pool = Some(Arc::new(pool));
        }
        Ok(())
    }

    pub(crate) fn shared_cpu_workers(&self) -> Option<Arc<rayon::ThreadPool>> {
        self.cpu_worker_pool.clone()
    }

    pub(crate) fn cpu_workers(&self) -> Option<&rayon::ThreadPool> {
        self.cpu_worker_pool.as_deref()
    }

    pub(crate) fn weight_read_threads(&self) -> usize {
        if self.parallel_weight_reads {
            self.cpu_workers()
                .map_or(0, rayon::ThreadPool::current_num_threads)
        } else {
            0
        }
    }

    pub(crate) fn expert_read_ahead_bytes(&self) -> usize {
        self.prefetch.as_ref().map_or(0, Prefetcher::bytes)
    }

    pub(crate) fn enable_resident_experts_first(&mut self, rows: usize) -> io::Result<()> {
        let Some(scratch) = self.expert.as_mut().filter(|_| self.routed.is_some()) else {
            return Ok(());
        };
        let count = scratch.group_size.saturating_sub(1);
        if count == 0 || count >= usize::BITS as usize || rows == 0 {
            return Err(io::Error::other(
                "unsupported resident-first expert geometry",
            ));
        }
        let bytes = rows
            .checked_mul(size_of::<f32>())
            .and_then(|bytes| bytes.checked_mul(count))
            .ok_or_else(|| io::Error::other("resident-first output buffer overflow"))?;
        scratch.routed_outputs = Some(Buffer::new(bytes)?);
        Ok(())
    }

    pub(crate) fn resident_experts_first_bytes(&self) -> usize {
        self.expert
            .as_ref()
            .and_then(|scratch| scratch.routed_outputs.as_ref())
            .map_or(0, |buffer| buffer.bytes)
    }

    pub(crate) fn enable_resident_expert_batch(&mut self, rows: usize) -> io::Result<()> {
        let Some(scratch) = self
            .expert
            .as_mut()
            .filter(|_| self.fused_expert_gate_up && self.routed.is_some())
        else {
            return Ok(());
        };
        if scratch.group_size < 3 || rows == 0 {
            return Ok(());
        }
        let capacity = MAX_Q8_BATCH;
        let buffer = |values: usize| {
            capacity
                .checked_mul(values)
                .and_then(|count| count.checked_mul(size_of::<f32>()))
                .ok_or_else(|| io::Error::other("resident expert batch buffer overflow"))
                .and_then(Buffer::new)
        };
        scratch.resident_batch = Some(ResidentBatch {
            hidden: buffer(scratch.width)?,
            outputs: buffer(rows)?,
            capacity,
        });
        Ok(())
    }

    pub(crate) fn resident_expert_batch_bytes(&self) -> usize {
        self.expert
            .as_ref()
            .and_then(|scratch| scratch.resident_batch.as_ref())
            .map_or(0, |batch| batch.hidden.bytes + batch.outputs.bytes)
    }

    pub(crate) fn set_fused_expert_gate_up(&mut self, enabled: bool) {
        self.fused_expert_gate_up = enabled && self.expert.is_some();
    }

    pub(crate) fn has_fused_expert_gate_up(&self) -> bool {
        self.fused_expert_gate_up
    }

    pub fn enable_profile(&mut self) -> io::Result<()> {
        let count = self.expert.as_ref().map_or(1, |scratch| {
            scratch.group_size * 4 + usize::from(scratch.routed_outputs.is_some())
        });
        let count = count.max(
            self.prefill
                .as_ref()
                .map_or(0, PrefillScratch::profile_capacity),
        );
        self.profile = Some(Profiling {
            kernels: (0..count)
                .map(|_| Ok((Event::new()?, Event::new()?, "")))
                .collect::<io::Result<_>>()?,
            stats: GpuProfile::default(),
            cold_routes: HashSet::new(),
            #[cfg(feature = "hip")]
            split_gate: None,
            pending: 0,
        });
        Ok(())
    }

    pub fn take_profile(&mut self) -> GpuProfile {
        let reserved = self.staging_buffer_bytes();
        self.profile
            .as_mut()
            .map(|profile| {
                let mut stats = std::mem::take(&mut profile.stats);
                stats.staging_buffer_bytes = reserved;
                stats
            })
            .unwrap_or_default()
    }

    pub fn rows(
        &mut self,
        model: &Gguf,
        tensor: &str,
        first_row: u64,
        input: &[f32],
        output: &mut [f32],
    ) -> io::Result<()> {
        self.rows_while(model, tensor, first_row, input, output, || ())
    }

    pub(crate) fn rows_while<T>(
        &mut self,
        model: &Gguf,
        tensor: &str,
        first_row: u64,
        input: &[f32],
        output: &mut [f32],
        host_work: impl FnOnce() -> T,
    ) -> io::Result<T> {
        self.enqueue_rows(model, tensor, first_row, input, output.len())?;
        let result = host_work();
        self.download(output)?;
        Ok(result)
    }

    /// Project contiguous groups with separate inputs, then project the joined output.
    /// Both matrices must fit in the resident cache to use the combined path.
    pub(crate) fn project_grouped(
        &mut self,
        model: &Gguf,
        (grouped, dense): (&str, &str),
        (groups, rows_per_group): (usize, usize),
        input: &[f32],
        output: &mut [f32],
    ) -> io::Result<bool> {
        let Some(projection) = self.grouped_projection(
            model,
            (grouped, dense),
            (groups, rows_per_group),
            input.len(),
            output.len(),
        )?
        else {
            return Ok(false);
        };
        self.upload_activation(self.input.address, input)?;
        self.run_grouped_projection(projection, output)?;
        Ok(true)
    }

    fn grouped_projection(
        &self,
        model: &Gguf,
        (grouped, dense): (&str, &str),
        (groups, rows_per_group): (usize, usize),
        input_len: usize,
        output_len: usize,
    ) -> io::Result<Option<GroupedProjection>> {
        let Some(resident) = &self.resident else {
            return Ok(None);
        };
        if groups == 0 || !input_len.is_multiple_of(groups) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid grouped projection geometry",
            ));
        }
        let columns = input_len / groups;
        let joined = groups
            .checked_mul(rows_per_group)
            .ok_or_else(|| io::Error::other("grouped projection output size overflow"))?;
        let (Some(grouped), Some(dense)) = (
            Self::resident_projection(resident, model, grouped, columns, joined)?,
            Self::resident_projection(resident, model, dense, joined, output_len)?,
        ) else {
            return Ok(None);
        };
        self.input.require(
            "grouped input and final output",
            input_len.max(output_len) * size_of::<f32>(),
        )?;
        self.output
            .require("grouped intermediate", joined * size_of::<f32>())?;
        Ok(Some(GroupedProjection {
            grouped,
            dense,
            columns,
            groups,
        }))
    }

    fn run_grouped_projection(
        &mut self,
        projection: GroupedProjection,
        output: &mut [f32],
    ) -> io::Result<()> {
        self.enqueue_grouped_projection(projection)?;
        self.download_bytes(
            self.input.address,
            output.as_mut_ptr().cast(),
            size_of_val(output),
        )
    }

    fn enqueue_grouped_projection(&mut self, projection: GroupedProjection) -> io::Result<()> {
        let GroupedProjection {
            grouped,
            dense,
            columns,
            groups,
        } = projection;
        let input = self.input.address;
        let joined = self.output.address;
        let rounded_a = self.q8_attention_output
            && self.project_dense_q8(grouped, input, joined, columns, groups)?;
        if !rounded_a {
            let rows = u32::try_from(grouped.rows / groups).map_err(io::Error::other)?;
            let columns = u32::try_from(columns).map_err(io::Error::other)?;
            let groups = u32::try_from(groups).map_err(io::Error::other)?;
            let wave32 =
                grouped.kind == TensorType::Q6K && self.uses_wave32(grouped.kind, columns, rows);
            self.launch("launch grouped packed matvec", |_| unsafe {
                ds_gpu_grouped_matvec(
                    grouped.kind as u32,
                    grouped.weights,
                    input,
                    joined,
                    rows,
                    columns,
                    groups,
                    wave32,
                )
            })?;
            if let Some(profile) = &mut self.profile {
                profile.stats.wave32_matvec_calls += u64::from(wave32);
            }
        }
        let rounded_b = self.q8_attention_output
            && self.project_dense_q8(dense, joined, input, grouped.rows, 1)?;
        if !rounded_b {
            self.matvec(
                dense.kind,
                dense.weights,
                joined,
                input,
                (grouped.rows, dense.rows, false),
            )?;
        }
        if let Some(profile) = &mut self.profile {
            profile.stats.resident_weight_calls += 2;
            profile.stats.resident_weight_bytes += grouped.bytes + dense.bytes;
            profile.stats.grouped_projection_calls += 1;
            profile.stats.attention_rounding.output_a_q8_1 += u64::from(rounded_a);
            profile.stats.attention_rounding.output_b_q8_1 += u64::from(rounded_b);
            profile.stats.dense_q8_projections += u64::from(rounded_a) + u64::from(rounded_b);
        }
        Ok(())
    }

    fn dense_q8_input_for(&self, kind: TensorType) -> Option<&Buffer> {
        self.dense_q8_input
            .as_ref()
            .filter(|_| Self::supports_dense_q8(kind))
    }

    pub(crate) fn supports_dense_q8(kind: TensorType) -> bool {
        matches!(kind, TensorType::Q8_0 | TensorType::Q4K | TensorType::Q6K)
            || (cfg!(feature = "hip") && kind == TensorType::Q5K)
    }

    fn project_dense_q8(
        &mut self,
        projection: ResidentProjection,
        input: *const c_void,
        output: *mut c_void,
        columns: usize,
        groups: usize,
    ) -> io::Result<bool> {
        let Some(packed) = self.dense_q8_input_for(projection.kind) else {
            return Ok(false);
        };
        let total_columns = columns
            .checked_mul(groups)
            .ok_or_else(|| io::Error::other("Q8_1 projection input width overflow"))?;
        let columns_on_device = u32::try_from(total_columns).map_err(io::Error::other)?;
        let required = total_columns.div_ceil(32) * 36;
        packed.require("Q8_1 projection input", required)?;
        let packed = packed.address;
        let rows = u32::try_from(projection.rows / groups).map_err(io::Error::other)?;
        let columns = u32::try_from(columns).map_err(io::Error::other)?;
        let groups = u32::try_from(groups).map_err(io::Error::other)?;
        self.launch("pack Q8_1 projection input", |_| unsafe {
            ds_gpu_pack_dense_q8(input, packed, columns_on_device)
        })?;
        #[cfg(feature = "cuda")]
        if self.compact_attention(
            projection,
            packed,
            [output, std::ptr::null_mut()],
            columns as usize,
            groups as usize,
            1,
        )? {
            return Ok(true);
        }
        self.launch("launch Q8_1 dense projection", |_| unsafe {
            ds_gpu_grouped_dense_q8(
                projection.kind as u32,
                projection.weights,
                packed,
                output,
                rows,
                columns,
                groups,
            )
        })?;
        Ok(true)
    }

    fn resident_projection(
        resident: &ResidentWeights,
        model: &Gguf,
        name: &str,
        columns: usize,
        rows: usize,
    ) -> io::Result<Option<ResidentProjection>> {
        let info = model.tensor(name)?;
        let bytes = matrix_bytes(info, columns, rows)?;
        Ok(resident
            .address(name, 0, info.row_bytes, bytes)
            .map(|weights| ResidentProjection {
                kind: info.kind,
                weights,
                bytes,
                rows,
            }))
    }

    pub(crate) fn set_fused_paired_projections(&mut self, enabled: bool) {
        self.fused_paired_projections = enabled;
    }

    pub(crate) fn has_fused_paired_projections(&self) -> bool {
        self.fused_paired_projections
    }

    fn enqueue_projection_pair(
        &mut self,
        columns: usize,
        pair: [(ResidentProjection, *mut c_void); 2],
    ) -> io::Result<()> {
        self.enqueue_projection_pair_from(self.input.address, columns, pair)
    }

    fn enqueue_projection_pair_from(
        &mut self,
        input: *const c_void,
        columns: usize,
        [(first, first_output), (second, second_output)]: [(ResidentProjection, *mut c_void); 2],
    ) -> io::Result<()> {
        let width = u32::try_from(columns).map_err(io::Error::other)?;
        let first_rows = u32::try_from(first.rows).map_err(io::Error::other)?;
        let second_rows = u32::try_from(second.rows).map_err(io::Error::other)?;
        if self.fused_paired_projections
            && first.kind == second.kind
            && !self.uses_wave32(first.kind, width, first_rows)
            && !self.uses_wave32(second.kind, width, second_rows)
        {
            self.launch("launch paired packed matvec", |_| unsafe {
                ds_gpu_paired_matvec(
                    first.kind as u32,
                    first.weights,
                    second.weights,
                    input,
                    first_output,
                    second_output,
                    first_rows,
                    second_rows,
                    width,
                )
            })?;
            if let Some(profile) = &mut self.profile {
                profile.stats.fused_paired_projection_calls += 1;
            }
            return Ok(());
        }
        for (matrix, output) in [(first, first_output), (second, second_output)] {
            self.matvec(
                matrix.kind,
                matrix.weights,
                input,
                output,
                (columns, matrix.rows, false),
            )?;
        }
        Ok(())
    }

    pub(crate) fn project_normalized_query_and_kv(
        &mut self,
        model: &Gguf,
        [q_a, q_b, kv]: [&str; 3],
        layer: usize,
        (q_rows, kv_rows): (usize, usize),
        input: &[f32],
        epsilon: f32,
    ) -> io::Result<Option<Vec<f32>>> {
        let Some(projection) =
            self.query_projection(model, [q_a, q_b, kv], layer, (q_rows, kv_rows), input.len())?
        else {
            return Ok(None);
        };
        self.enqueue_normalized_query_and_kv(projection, input, epsilon)?;
        let mut output = vec![0.0; q_rows + kv_rows];
        self.download(&mut output)?;
        Ok(Some(output))
    }

    fn query_q8_input_for(&self, kind: TensorType) -> Option<&Buffer> {
        self.query_q8_input
            .as_ref()
            .filter(|_| Self::supports_dense_q8(kind))
    }

    fn query_pair_supports_q8(&self, q_a: ResidentProjection, kv: ResidentProjection) -> bool {
        self.query_q8_input_for(q_a.kind).is_some() && self.query_q8_input_for(kv.kind).is_some()
    }

    fn project_query_first_pair(
        &mut self,
        input: *const c_void,
        columns: usize,
        [(q_a, low_rank), (kv, kv_output)]: [(ResidentProjection, *mut c_void); 2],
    ) -> io::Result<bool> {
        let Some(packed) = self
            .query_q8_input_for(q_a.kind)
            .filter(|_| self.query_q8_input_for(kv.kind).is_some())
        else {
            return Ok(false);
        };
        packed.require("Q8_1 query input", columns.div_ceil(32) * 36)?;
        let packed = packed.address;
        self.launch("pack Q8_1 query input", |_| unsafe {
            ds_gpu_pack_dense_q8(input, packed, columns as u32)
        })?;
        if self.fused_paired_projections && q_a.kind == kv.kind {
            self.launch("project q_a and kv with shared Q8_1", |_| unsafe {
                ds_gpu_dense_q8_pair(
                    q_a.kind as u32,
                    q_a.weights,
                    kv.weights,
                    packed,
                    low_rank,
                    kv_output,
                    q_a.rows as u32,
                    kv.rows as u32,
                    columns as u32,
                )
            })?;
        } else {
            for (matrix, output) in [(q_a, low_rank), (kv, kv_output)] {
                self.launch("project Attention input with Q8_1", |_| unsafe {
                    ds_gpu_grouped_dense_q8(
                        matrix.kind as u32,
                        matrix.weights,
                        packed,
                        output,
                        matrix.rows as u32,
                        columns as u32,
                        1,
                    )
                })?;
            }
        }
        if let Some(profile) = &mut self.profile {
            profile.stats.dense_q8_projections += 2;
            profile.stats.attention_rounding.q_a_kv_q8_1_pairs += 1;
        }
        Ok(true)
    }

    fn project_normalized_q_b(
        &mut self,
        q_b: ResidentProjection,
        low_rank: *mut c_void,
        norm: *const c_void,
        width: u32,
        epsilon: f32,
        output: *mut c_void,
    ) -> io::Result<bool> {
        let Some(packed) = self.query_q8_input_for(q_b.kind) else {
            return Ok(false);
        };
        packed.require("Q8_1 normalized query", (width as usize).div_ceil(32) * 36)?;
        let packed = packed.address;
        self.launch("normalize and pack Q8_1 query", |_| unsafe {
            ds_gpu_rms_pack_dense_q8(low_rank, norm, width, epsilon, packed)
        })?;
        #[cfg(feature = "cuda")]
        let compact = self.compact_attention(
            q_b,
            packed,
            [output, std::ptr::null_mut()],
            width as usize,
            1,
            1,
        )?;
        #[cfg(feature = "hip")]
        let compact = false;
        if !compact {
            self.launch("project q_b with Q8_1", |_| unsafe {
                ds_gpu_grouped_dense_q8(
                    q_b.kind as u32,
                    q_b.weights,
                    packed,
                    output,
                    q_b.rows as u32,
                    width,
                    1,
                )
            })?;
        }
        if let Some(profile) = &mut self.profile {
            profile.stats.dense_q8_projections += 1;
            profile.stats.attention_rounding.q_b_q8_1 += 1;
        }
        Ok(true)
    }

    fn query_projection(
        &self,
        model: &Gguf,
        [q_a, q_b, kv]: [&str; 3],
        layer: usize,
        (q_rows, kv_rows): (usize, usize),
        input_len: usize,
    ) -> io::Result<Option<QueryProjection>> {
        let (Some(norms), Some(resident)) = (&self.query_norms, &self.resident) else {
            return Ok(None);
        };
        let rank = norms.width;
        let (Some(q_a), Some(q_b), Some(kv)) = (
            Self::resident_projection(resident, model, q_a, input_len, rank)?,
            Self::resident_projection(resident, model, q_b, rank, q_rows)?,
            Self::resident_projection(resident, model, kv, input_len, kv_rows)?,
        ) else {
            return Ok(None);
        };
        let norm_bytes = rank * size_of::<f32>();
        norms
            .weights
            .require("query norm weights", (layer + 1) * norm_bytes)?;
        let norm = norms.weights.at(layer * norm_bytes);
        self.input.require(
            "query projection input and scratch",
            input_len * size_of::<f32>() + norm_bytes,
        )?;
        self.output
            .require("query and KV output", (q_rows + kv_rows) * size_of::<f32>())?;
        Ok(Some(QueryProjection {
            q_a,
            q_b,
            kv,
            norm,
            rank,
        }))
    }

    fn enqueue_normalized_query_and_kv(
        &mut self,
        projection: QueryProjection,
        input: &[f32],
        epsilon: f32,
    ) -> io::Result<()> {
        let address = self.input.address;
        self.upload_activation(address, input)?;
        self.enqueue_normalized_query_and_kv_from(projection, address, input.len(), epsilon)
    }

    fn enqueue_normalized_query_and_kv_from(
        &mut self,
        projection: QueryProjection,
        input: *const c_void,
        columns: usize,
        epsilon: f32,
    ) -> io::Result<()> {
        let kv_output = self.output.at(projection.q_b.rows * size_of::<f32>());
        self.enqueue_query_and_kv_to(
            projection,
            input,
            columns,
            epsilon,
            [self.output.address, kv_output],
        )
    }

    fn enqueue_query_and_kv_to(
        &mut self,
        projection: QueryProjection,
        input: *const c_void,
        columns: usize,
        epsilon: f32,
        [query, kv_output]: [*mut c_void; 2],
    ) -> io::Result<()> {
        let QueryProjection {
            q_a,
            q_b,
            kv,
            norm,
            rank,
        } = projection;
        let low_rank = self.input.at(columns * size_of::<f32>());
        let width = u32::try_from(rank).map_err(io::Error::other)?;
        let pair = [(q_a, low_rank), (kv, kv_output)];
        if !self.project_query_first_pair(input, columns, pair)? {
            self.enqueue_projection_pair_from(input, columns, pair)?;
        }
        if !self.project_normalized_q_b(q_b, low_rank, norm, width, epsilon, query)? {
            self.launch("normalize low-rank query", |_| unsafe {
                ds_gpu_rms_norm(low_rank, norm, width, epsilon)
            })?;
            self.matvec(
                q_b.kind,
                q_b.weights,
                low_rank,
                query,
                (rank, q_b.rows, false),
            )?;
        }
        if let Some(profile) = &mut self.profile {
            profile.stats.resident_weight_calls += 4;
            profile.stats.resident_weight_bytes +=
                q_a.bytes + q_b.bytes + kv.bytes + rank * size_of::<f32>();
            profile.stats.normalized_query_projection_calls += 1;
        }
        Ok(())
    }

    /// Reuse one activation upload for two resident matrices and download both results together.
    pub(crate) fn project_pair(
        &mut self,
        model: &Gguf,
        first: (&str, usize),
        second: (&str, usize),
        input: &[f32],
    ) -> io::Result<Option<Vec<f32>>> {
        let Some(resident) = &self.resident else {
            return Ok(None);
        };
        let lookup =
            |(name, rows)| Self::resident_projection(resident, model, name, input.len(), rows);
        let (Some(first_matrix), Some(second_matrix)) = (lookup(first)?, lookup(second)?) else {
            return Ok(None);
        };

        let first_bytes = first.1 * size_of::<f32>();
        let rows = first.1 + second.1;
        self.input.require("projection input", size_of_val(input))?;
        self.output
            .require("paired projection output", rows * size_of::<f32>())?;
        self.upload_activation(self.input.address, input)?;
        self.enqueue_projection_pair(
            input.len(),
            [
                (first_matrix, self.output.address),
                (second_matrix, self.output.at(first_bytes)),
            ],
        )?;
        let mut output = vec![0.0; rows];
        self.download(&mut output)?;
        if let Some(profile) = &mut self.profile {
            profile.stats.resident_weight_calls += 2;
            profile.stats.resident_weight_bytes += first_matrix.bytes + second_matrix.bytes;
            profile.stats.paired_projection_calls += 1;
        }
        Ok(Some(output))
    }

    pub(crate) fn enqueue_rows(
        &mut self,
        model: &Gguf,
        tensor: &str,
        first_row: u64,
        input: &[f32],
        rows: usize,
    ) -> io::Result<()> {
        // Queue a resident short projection without a blocking activation copy.
        #[cfg(feature = "hip")]
        if input.len() == 256
            && rows != 0
            && rows.is_multiple_of(4)
            && first_row == 0
            && let Ok(count) = u32::try_from(rows)
            && let Some(resident) = &self.resident
            && let Some(matrix) = Self::resident_projection(resident, model, tensor, 256, rows)?
            && matches!(matrix.kind, TensorType::F16)
            && matrix.weights.cast::<u16>().is_aligned()
        {
            self.output
                .require("projection output", rows * size_of::<f32>())?;
            if let Some(profile) = &mut self.profile {
                profile.stats.resident_weight_calls += 1;
                profile.stats.resident_weight_bytes += matrix.bytes;
            }
            return self.launch("inline F16 projection", |gpu| unsafe {
                ds_gpu_inline_f16_256(matrix.weights, input.as_ptr(), gpu.output.address, count)
            });
        }
        self.enqueue_rows_at(
            model,
            tensor,
            first_row,
            ActivationRow::Host(input),
            rows,
            0,
        )
    }

    // The independent projections use the original matvec and rounding.
    // Their outputs share one transfer back to the host.
    pub(crate) fn residual_projections(
        &mut self,
        model: &Gguf,
        row: usize,
        projections: &[(&str, usize)],
    ) -> io::Result<Vec<f32>> {
        let mut offset = 0;
        for &(name, rows) in projections {
            self.enqueue_rows_at(model, name, 0, ActivationRow::Residual(row), rows, offset)?;
            offset += rows;
        }
        let mut result = vec![0.; offset];
        self.download(&mut result)?;
        Ok(result)
    }

    fn enqueue_rows_at(
        &mut self,
        model: &Gguf,
        tensor: &str,
        first_row: u64,
        input: ActivationRow<'_>,
        rows: usize,
        offset: usize,
    ) -> io::Result<()> {
        let (src, columns) = match input {
            ActivationRow::Host(x) => {
                self.input.require("input", size_of_val(x))?;
                self.upload_activation(self.input.address, x)?;
                (self.input.address, x.len())
            }
            ActivationRow::Residual(row) if row < self.residual_rows() => {
                (self.residual_hidden(row), self.residual_width())
            }
            _ => return Err(io::Error::other("invalid residual projection row")),
        };
        self.output
            .require("projection output", (offset + rows) * size_of::<f32>())?;
        let dst = self.output.at(offset * size_of::<f32>());
        let info = model.tensor(tensor)?;
        let bytes = matrix_bytes(info, columns, rows)?;
        let bf16_row = columns * 2;
        let bf16_bytes = bf16_row * rows;
        if let Some(weights) = self.resident.as_ref().and_then(|resident| {
            resident.bf16_address(tensor, first_row, bf16_row as u64, bf16_bytes)
        }) {
            if let Some(profile) = &mut self.profile {
                profile.stats.bf16_weight_projections += 1;
                profile.stats.resident_weight_calls += 1;
                profile.stats.resident_weight_bytes += bf16_bytes;
            }
            return self.matvec(TensorType::Bf16, weights, src, dst, (columns, rows, false));
        }
        let weights =
            self.weight_address(model, tensor, first_row, bytes, info.row_bytes, false)?;
        self.matvec(info.kind, weights, src, dst, (columns, rows, false))
    }

    pub(crate) fn enqueue_bf16_projection_batch(
        &mut self,
        model: &Gguf,
        name: &str,
        input: &[f32],
        columns: usize,
        rows: usize,
    ) -> io::Result<()> {
        if columns == 0 || rows == 0 || input.is_empty() || !input.len().is_multiple_of(columns) {
            return Err(io::Error::other(
                "invalid batched BF16 projection dimensions",
            ));
        }
        let batch = input.len() / columns;
        let row_bytes = columns
            .checked_mul(size_of::<u16>())
            .ok_or_else(|| io::Error::other("batched BF16 projection row size overflow"))?;
        let weight_bytes = row_bytes
            .checked_mul(rows)
            .ok_or_else(|| io::Error::other("batched BF16 projection size overflow"))?;
        let output_bytes = size_of::<f32>()
            .checked_mul(rows)
            .and_then(|size| size.checked_mul(batch))
            .ok_or_else(|| io::Error::other("batched BF16 projection output size overflow"))?;
        let weights = self
            .resident
            .as_ref()
            .and_then(|resident| {
                if model.tensors.get(name)?.kind == TensorType::Bf16 {
                    resident.address(name, 0, row_bytes as u64, weight_bytes)
                } else {
                    resident.bf16_address(name, 0, row_bytes as u64, weight_bytes)
                }
            })
            .ok_or_else(|| io::Error::other("batched BF16 projection requires resident weights"))?;
        self.input
            .require("batched BF16 projection input", size_of_val(input))?;
        self.output
            .require("batched BF16 projection output", output_bytes)?;
        let rows = u32::try_from(rows).map_err(io::Error::other)?;
        let columns = u32::try_from(columns).map_err(io::Error::other)?;
        let count = u32::try_from(batch).map_err(io::Error::other)?;
        self.upload_activation(self.input.address, input)?;
        self.launch("launch batched BF16 projection", |gpu| unsafe {
            ds_gpu_batched_bf16_matvec(
                weights,
                gpu.input.address,
                gpu.output.address,
                rows,
                columns,
                count,
            )
        })?;
        if let Some(profile) = &mut self.profile {
            profile.stats.bf16_weight_projections += batch as u64;
            profile.stats.resident_weight_calls += batch as u64;
            profile.stats.resident_weight_bytes += batch * weight_bytes;
        }
        Ok(())
    }

    pub(crate) fn residual_router_logits(
        &mut self,
        model: &Gguf,
        tensor: &str,
        row: usize,
        output: &mut [f32],
    ) -> io::Result<()> {
        self.enqueue_residual_router(model, tensor, row, output.len())?;
        self.download(output)
    }

    fn enqueue_residual_router(
        &mut self,
        model: &Gguf,
        name: &str,
        row: usize,
        rows: usize,
    ) -> io::Result<()> {
        let columns = self.residual_width();
        let info = model.tensor(name)?;
        let bytes = matrix_bytes(info, columns, rows)?;
        let weights = self.weight_address(model, name, 0, bytes, info.row_bytes, false)?;
        self.matvec(
            info.kind,
            weights,
            self.residual_hidden(row),
            self.output.address,
            (columns, rows, false),
        )
    }

    pub(crate) fn route_experts(
        &mut self,
        model: &Gguf,
        (tensor, layer): (&str, usize),
        input: ActivationRow<'_>,
        logits: &mut [f32],
        choices: &mut [RouterChoice],
    ) -> io::Result<RouterResult> {
        let Some(router) = &self.router else {
            return Ok(RouterResult::Disabled);
        };
        let (logit_bytes, choice_bytes) = (size_of_val(logits), size_of_val(choices));
        router
            .bias
            .require("router bias", (layer + 1) * logit_bytes)?;
        router.choices.require("router choices", choice_bytes)?;
        let bias = router.bias.at(layer * logit_bytes);
        let selected = router.choices.address;
        let count = u32::try_from(logits.len()).map_err(io::Error::other)?;
        let top = u32::try_from(choices.len()).map_err(io::Error::other)?;
        match input {
            ActivationRow::Host(input) => {
                self.enqueue_rows(model, tensor, 0, input, logits.len())?
            }
            ActivationRow::Residual(row) => {
                self.enqueue_residual_router(model, tensor, row, logits.len())?
            }
        }
        self.launch("select router experts", |gpu| unsafe {
            ds_gpu_router_topk(gpu.output.address, bias, selected, count, top)
        })?;
        self.download_bytes(selected, choices.as_mut_ptr().cast(), choice_bytes)?;
        let ambiguous = choices[0].id == u32::MAX;
        if let Some(profile) = &mut self.profile {
            profile.stats.gpu_router_calls += 1;
            profile.stats.gpu_router_fallbacks += u64::from(ambiguous);
        }
        if ambiguous {
            self.download(logits)?;
            Ok(RouterResult::Ambiguous)
        } else {
            Ok(RouterResult::Selected)
        }
    }

    /// Route all residual rows against one shared gate. Only near ties need their logits on the host.
    pub(crate) fn route_residual_window<const EXPERTS: usize, const TOP: usize>(
        &mut self,
        model: &Gguf,
        (tensor, layer): (&str, usize),
        logits: &mut [[f32; EXPERTS]],
        choices: &mut [[RouterChoice; TOP]],
    ) -> io::Result<bool> {
        if !(2..=self.residual_rows()).contains(&choices.len()) {
            return Err(io::Error::other("invalid residual router window"));
        }
        if choices.len() != logits.len() {
            return Err(io::Error::other("invalid residual router logits"));
        }
        for (i, (scores, selected)) in logits
            .chunks_mut(128)
            .zip(choices.chunks_mut(128))
            .enumerate()
        {
            if selected.len() < 2
                || !self.route_window(
                    model,
                    (tensor, layer),
                    (self.residual_hidden(i * 128), self.residual_width()),
                    scores,
                    selected,
                )?
            {
                return Ok(false);
            }
        }
        Ok(true)
    }

    pub(crate) fn route_host_window<const EXPERTS: usize, const TOP: usize>(
        &mut self,
        model: &Gguf,
        (tensor, layer): (&str, usize),
        input: &[f32],
        logits: &mut [[f32; EXPERTS]],
        choices: &mut [[RouterChoice; TOP]],
    ) -> io::Result<bool> {
        let rows = choices.len();
        let width = input.len().checked_div(rows).unwrap_or(0);
        if rows < 2 || width == 0 || input.len() != rows * width {
            return Err(io::Error::other("invalid host router window"));
        }
        self.input
            .require("router window input", size_of_val(input))?;
        self.upload_activation(self.input.address, input)?;
        self.route_window(
            model,
            (tensor, layer),
            (self.input.address, width),
            logits,
            choices,
        )
    }

    fn route_window<const EXPERTS: usize, const TOP: usize>(
        &mut self,
        model: &Gguf,
        (tensor, layer): (&str, usize),
        (input, width): (*const c_void, usize),
        logits: &mut [[f32; EXPERTS]],
        choices: &mut [[RouterChoice; TOP]],
    ) -> io::Result<bool> {
        let Some(router) = &self.router else {
            return Ok(false);
        };
        let info = model.tensor(tensor)?;
        let bf16 = cfg!(feature = "hip")
            && info.kind == TensorType::Bf16
            && choices.len() <= u16::MAX as usize;
        if !bf16 && info.kind != TensorType::F32 {
            return Ok(false);
        }
        let tokens = choices.len();
        if tokens < 2 || logits.len() != tokens || TOP != router.top {
            return Err(io::Error::other("invalid router window"));
        }
        let logit_bytes = size_of::<[f32; EXPERTS]>();
        let choice_bytes = size_of_val(choices);
        router
            .bias
            .require("router bias", (layer + 1) * logit_bytes)?;
        router
            .choices
            .require("router window choices", choice_bytes)?;
        self.output
            .require("router window logits", size_of_val(logits))?;
        let bias = router.bias.at(layer * logit_bytes);
        let selected = router.choices.address;
        let bytes = matrix_bytes(info, width, EXPERTS)?;
        let weights = self.weight_address(model, tensor, 0, bytes, info.row_bytes, false)?;
        #[cfg(feature = "hip")]
        let paired = self.pairs.is_some()
            && (tokens, width, EXPERTS, TOP) == (2, 5120, 384, 6)
            && (!bf16 || weights.cast::<u16>().is_aligned());
        #[cfg(not(feature = "hip"))]
        let paired = false;
        if paired {
            #[cfg(feature = "hip")]
            self.launch("project and select router pair", |gpu| unsafe {
                ds_gpu_route_pair(
                    gpu.aql_pair(),
                    weights,
                    input,
                    gpu.output.address,
                    bias,
                    selected,
                    bf16,
                )
            })?;
        } else {
            self.launch("project router window", |gpu| unsafe {
                if bf16 {
                    return ds_gpu_batched_bf16_matvec(
                        weights,
                        input,
                        gpu.output.address,
                        EXPERTS as u32,
                        width as u32,
                        tokens as u32,
                    );
                }
                ds_gpu_f32_matvec_batch(
                    weights,
                    input,
                    gpu.output.address,
                    width as u32,
                    EXPERTS as u32,
                    tokens as u32,
                )
            })?;
            self.launch("select router experts across window", |gpu| unsafe {
                ds_gpu_router_topk_batch(
                    gpu.output.address,
                    bias,
                    selected,
                    EXPERTS as u32,
                    TOP as u32,
                    tokens as u32,
                )
            })?;
        }
        self.download_bytes(selected, choices.as_mut_ptr().cast(), choice_bytes)?;
        let mut fallbacks = 0;
        for (row, (choices, logits)) in choices.iter().zip(logits).enumerate() {
            if choices[0].id == u32::MAX {
                self.download_bytes(
                    self.output.at(row * logit_bytes),
                    logits.as_mut_ptr().cast(),
                    logit_bytes,
                )?;
                fallbacks += 1;
            }
        }
        if let Some(profile) = &mut self.profile {
            profile.stats.gpu_router_calls += tokens as u64;
            profile.stats.gpu_router_fallbacks += fallbacks;
        }
        Ok(true)
    }

    pub fn unpack_row(
        &mut self,
        model: &Gguf,
        name: &str,
        row: u64,
        output: &mut [f32],
    ) -> io::Result<()> {
        self.unpack_rows(model, name, row, output.len(), output)
    }

    pub(crate) fn unpack_rows(
        &mut self,
        model: &Gguf,
        name: &str,
        first: u64,
        columns: usize,
        output: &mut [f32],
    ) -> io::Result<()> {
        let tensor = model.tensor(name)?;
        if columns == 0 || !output.len().is_multiple_of(columns) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "unpack output must contain complete rows",
            ));
        }
        let rows = output.len() / columns;
        self.output.require("output", size_of_val(output))?;
        let weights = self.matrix_address(model, (name, first), tensor, columns, rows, false)?;
        self.enqueue_unpack(tensor.kind, weights, self.output.address, (columns, rows))?;
        self.download(output)
    }

    fn enqueue_unpack(
        &mut self,
        kind: TensorType,
        packed: *const c_void,
        destination: *mut c_void,
        (columns, rows): (usize, usize),
    ) -> io::Result<()> {
        let columns = u32::try_from(columns).map_err(io::Error::other)?;
        let rows = u32::try_from(rows).map_err(io::Error::other)?;
        self.launch("unpack packed rows", |_| unsafe {
            ds_gpu_unpack_rows(kind as u32, packed, destination, columns, rows)
        })
    }

    pub(crate) fn enqueue_rows_q8(
        &mut self,
        model: &Gguf,
        name: &str,
        input: &[f32],
        rows: usize,
    ) -> io::Result<bool> {
        #[cfg(feature = "cuda")]
        if self.project_output_q6(name, input, input.len(), rows)? {
            return Ok(true);
        }
        let matrix = model.tensor(name)?;
        if self.dense_q8_input_for(matrix.kind).is_none() {
            return Ok(false);
        }
        self.input
            .require("Q8_1 projection input", size_of_val(input))?;
        self.output
            .require("Q8_1 projection output", rows * size_of::<f32>())?;
        let bytes = matrix_bytes(matrix, input.len(), rows)?;
        let weights = self.weight_address(model, name, 0, bytes, matrix.row_bytes, false)?;
        self.upload_activation(self.input.address, input)?;
        self.project_dense_q8(
            ResidentProjection {
                kind: matrix.kind,
                weights,
                bytes,
                rows,
            },
            self.input.address,
            self.output.address,
            input.len(),
            1,
        )?;
        Ok(true)
    }

    fn resident_q8_output_projection(
        &self,
        model: &Gguf,
        name: &str,
        columns: usize,
        rows: usize,
    ) -> io::Result<Option<ResidentProjection>> {
        let Some(resident) = &self.resident else {
            return Ok(None);
        };
        // Only share the weight read when the scalar path already uses Q8_1.
        if self.dense_q8_input.is_none() {
            return Ok(None);
        }
        Ok(
            Self::resident_projection(resident, model, name, columns, rows)?.filter(|projection| {
                matches!(projection.kind, TensorType::Q8_0 | TensorType::Q6K)
                    || (cfg!(feature = "hip") && projection.kind == TensorType::Q5K)
            }),
        )
    }

    pub(crate) fn reserve_resident_output_window(
        &mut self,
        model: &Gguf,
        name: &str,
        columns: usize,
        rows: usize,
    ) -> io::Result<usize> {
        if self
            .resident_q8_output_projection(model, name, columns, rows)?
            .is_none()
        {
            return Ok(0);
        }
        let max_rows = if columns.is_multiple_of(256) && rows.is_multiple_of(4) {
            MAX_OUTPUT_WINDOW
        } else {
            2
        };
        for count in (2..=max_rows).rev() {
            if self.input.bytes < count * columns * size_of::<f32>() {
                continue;
            }
            match self.reserve_dense_q8_input(count * columns).and_then(|()| {
                let bytes = count * rows * size_of::<f32>();
                if self.output.bytes < bytes {
                    self.output = Buffer::new(bytes)?;
                }
                Ok(())
            }) {
                Ok(()) => return Ok(count),
                Err(error) if error.kind() == io::ErrorKind::OutOfMemory => continue,
                Err(error) => return Err(error),
            }
        }
        Ok(0)
    }

    pub(crate) fn enqueue_resident_output_window(
        &mut self,
        model: &Gguf,
        name: &str,
        input: &[f32],
        columns: usize,
        rows: usize,
    ) -> io::Result<()> {
        #[cfg(feature = "cuda")]
        if self.project_output_q6(name, input, columns, rows)? {
            return Ok(());
        }
        let count = input.len() / columns;
        let projection = self
            .resident_q8_output_projection(model, name, columns, rows)?
            .filter(|_| input.len() == count * columns && (2..=MAX_OUTPUT_WINDOW).contains(&count))
            .ok_or_else(|| {
                io::Error::other(
                    "output window requires aligned inputs and a resident Q8_1 projection",
                )
            })?;
        self.output
            .require("output window", count * rows * size_of::<f32>())?;
        self.pack_dense_q8_rows(input)?;
        let packed = self.dense_q8_input.as_ref().expect("packed input").address;
        if count > 2 {
            return self.tensor_project(projection, packed, self.output.address, columns, 1, count);
        }
        self.launch("project paired output", |gpu| unsafe {
            ds_gpu_two_input_dense_q8(
                projection.kind as u32,
                projection.weights,
                packed,
                gpu.output.address,
                gpu.output.at(rows * size_of::<f32>()),
                rows as u32,
                columns as u32,
                1,
            )
        })
    }

    pub(crate) fn pack_dense_q8_rows(&mut self, input: &[f32]) -> io::Result<()> {
        if input.is_empty() || !input.len().is_multiple_of(32) {
            return Err(io::Error::other("invalid dense Q8_1 projection input"));
        }
        self.input.require("dense Q8_1 input", size_of_val(input))?;
        let packed = self
            .dense_q8_input
            .as_ref()
            .ok_or_else(|| io::Error::other("dense Q8_1 input is not reserved"))?;
        packed.require("dense Q8_1 input blocks", input.len() / 32 * 36)?;
        let packed = packed.address;
        let columns = u32::try_from(input.len()).map_err(io::Error::other)?;
        self.upload_activation(self.input.address, input)?;
        self.launch("pack shared Q8_1 projection inputs", |gpu| unsafe {
            ds_gpu_pack_dense_q8(gpu.input.address, packed, columns)
        })
    }

    /// Reuse the current packed input rows for a resident matrix.
    pub(crate) fn enqueue_shared_dense_q8(
        &mut self,
        model: &Gguf,
        name: &str,
        columns: usize,
        rows: usize,
        batch: usize,
    ) -> io::Result<()> {
        if columns == 0 || !columns.is_multiple_of(32) || rows == 0 || batch == 0 {
            return Err(io::Error::other(
                "invalid shared Q8_1 projection dimensions",
            ));
        }
        let packed_bytes = (columns / 32)
            .checked_mul(batch)
            .and_then(|n| n.checked_mul(36))
            .ok_or_else(|| io::Error::other("shared Q8_1 input size overflow"))?;
        let output_bytes = rows
            .checked_mul(batch)
            .and_then(|n| n.checked_mul(size_of::<f32>()))
            .ok_or_else(|| io::Error::other("shared Q8_1 output size overflow"))?;
        let resident = self
            .resident
            .as_ref()
            .ok_or_else(|| io::Error::other("shared Q8_1 projection requires resident weights"))?;
        let matrix = Self::resident_projection(resident, model, name, columns, rows)?
            .ok_or_else(|| io::Error::other("shared Q8_1 projection requires a resident matrix"))?;
        let packed = self
            .dense_q8_input_for(matrix.kind)
            .ok_or_else(|| io::Error::other("unsupported shared Q8_1 projection"))?;
        packed.require("shared Q8_1 input blocks", packed_bytes)?;
        self.output
            .require("shared Q8_1 projection output", output_bytes)?;
        let (rows, columns, batches) = (
            u32::try_from(rows).map_err(io::Error::other)?,
            u32::try_from(columns).map_err(io::Error::other)?,
            u32::try_from(batch).map_err(io::Error::other)?,
        );
        let packed = packed.address;
        self.launch("launch shared Q8_1 projection", |gpu| unsafe {
            ds_gpu_shared_dense_q8(
                matrix.kind as u32,
                matrix.weights,
                packed,
                gpu.output.address,
                rows,
                columns,
                batches,
            )
        })?;
        if let Some(profile) = &mut self.profile {
            profile.stats.resident_weight_calls += batch as u64;
            profile.stats.resident_weight_bytes += matrix.bytes * batch;
        }
        Ok(())
    }

    /// Select a token from the output, adding it as a correction if a base projection is supplied.
    pub(crate) fn greedy_output(&mut self, base: Option<&Self>, rows: usize) -> io::Result<u32> {
        self.greedy_output_row(base.map(|gpu| (gpu, 0)), rows)
    }

    pub(crate) fn greedy_output_row(
        &mut self,
        base: Option<(&Self, usize)>,
        rows: usize,
    ) -> io::Result<u32> {
        let bytes = rows * size_of::<f32>();
        self.output.require("greedy output", bytes)?;
        let (logits, bias) = if let Some((base, index)) = base {
            base.output
                .require("greedy base logits", (index + 1) * bytes)?;
            (
                base.output.at(index * bytes).cast_const(),
                self.output.address.cast_const(),
            )
        } else {
            (self.output.address.cast_const(), std::ptr::null())
        };
        self.pick_greedy_output(logits, bias, rows)
    }

    // Validate only consumed positions. An unused speculative row can have
    // non-finite logits without invalidating the accepted prefix.
    pub(crate) fn greedy_projected_rows(
        &mut self,
        rows: usize,
        tokens: &mut [u32],
    ) -> io::Result<()> {
        self.output
            .require("greedy output rows", tokens.len() * rows * size_of::<f32>())?;
        self.pick_greedy_rows(self.output.address, std::ptr::null(), rows, tokens)
    }

    fn pick_greedy_output(
        &mut self,
        logits: *const c_void,
        bias: *const c_void,
        rows: usize,
    ) -> io::Result<u32> {
        let mut tokens = [0];
        self.pick_greedy_rows(logits, bias, rows, &mut tokens)?;
        if tokens[0] as usize >= rows {
            return Err(io::Error::other("DS returned non-finite logits"));
        }
        Ok(tokens[0])
    }

    fn pick_greedy_rows(
        &mut self,
        logits: *const c_void,
        bias: *const c_void,
        rows: usize,
        tokens: &mut [u32],
    ) -> io::Result<()> {
        let count = u32::try_from(rows).map_err(io::Error::other)?;
        let batch = u32::try_from(tokens.len()).map_err(io::Error::other)?;
        // The projection has consumed its input before this queued
        // reduction overwrites it with partial maxima and the result tokens.
        self.input.require(
            "greedy workspace",
            tokens.len() * unsafe { ds_gpu_greedy_workspace_bytes() },
        )?;
        self.launch("select greedy tokens", |gpu| unsafe {
            ds_gpu_greedy_pick(logits, bias, gpu.input.address, count, batch)
        })?;
        self.download_bytes(
            self.input.address,
            tokens.as_mut_ptr().cast(),
            size_of_val(tokens),
        )
    }

    pub(crate) fn project_gathered_rows(
        &mut self,
        model: &Gguf,
        (table, indices): (&str, &[u64]),
        projection: &str,
        output: &mut [f32],
        round_input: bool,
    ) -> io::Result<bool> {
        let tensor = model.tensor(table)?;
        let width = usize::try_from(tensor.dimensions[0]).map_err(io::Error::other)?;
        let rows = indices.len();
        let packed_bytes = matrix_bytes(tensor, width, rows)?;
        let columns = width
            .checked_mul(rows)
            .ok_or_else(|| io::Error::other("gathered rows size overflow"))?;
        let input_bytes = columns
            .checked_mul(size_of::<f32>())
            .ok_or_else(|| io::Error::other("gathered input size overflow"))?;
        self.input.require("gathered rows", input_bytes)?;
        self.output.require(
            "gathered projection scratch",
            size_of_val(output).max(packed_bytes),
        )?;

        let matrix = model.tensor(projection)?;
        let bytes = matrix_bytes(matrix, columns, output.len())?;
        let weights = self.weight_address(model, projection, 0, bytes, matrix.row_bytes, false)?;
        self.gather_input(
            model,
            table,
            indices,
            self.output.address,
            self.input.address,
        )?;
        let rounded = round_input
            && self.project_dense_q8(
                ResidentProjection {
                    kind: matrix.kind,
                    weights,
                    bytes,
                    rows: output.len(),
                },
                self.input.address,
                self.output.address,
                columns,
                1,
            )?;
        if !rounded {
            self.matvec(
                matrix.kind,
                weights,
                self.input.address,
                self.output.address,
                (columns, output.len(), false),
            )?;
        }
        self.download(output)?;
        Ok(rounded)
    }

    fn gather_input(
        &mut self,
        model: &Gguf,
        table: &str,
        indices: &[u64],
        scratch: *mut c_void,
        input: *mut c_void,
    ) -> io::Result<()> {
        let tensor = model.tensor(table)?;
        let width = usize::try_from(tensor.dimensions[0]).map_err(io::Error::other)?;
        let rows = indices.len();
        let packed_bytes = matrix_bytes(tensor, width, rows)?;
        self.staging.resize(self.staging.len().max(packed_bytes), 0);
        let read_started = self.profile.is_some().then(Instant::now);
        let pool = self.cpu_worker_pool.as_deref().filter(|_| {
            (cfg!(feature = "cuda") || rows > 32) && self.parallel_weight_reads && rows > 1
        });
        let packed = &mut self.staging[..packed_bytes];
        let queued = match &mut self.gather {
            Some(reader) => reader.read(model, table, indices, packed)?,
            None => false,
        };
        if !queued {
            model.gather_rows(table, indices, packed, pool)?;
        }
        if let (Some(profile), Some(started)) = (&mut self.profile, read_started) {
            profile.stats.weight_read_ns += elapsed_ns(started);
            profile.stats.weight_read_bytes += packed_bytes;
            profile.stats.weight_read_calls += rows as u64;
            if queued || pool.is_some() {
                profile.stats.parallel_weight_read_calls += rows as u64;
            }
        }
        // The projection output is free until the unpack has consumed these bytes.
        let upload_started = self.profile.is_some().then(Instant::now);
        check("upload gathered packed rows", unsafe {
            ds_gpu_upload(scratch, self.staging.as_ptr().cast(), packed_bytes)
        })?;
        if let (Some(profile), Some(started)) = (&mut self.profile, upload_started) {
            profile.stats.weight_upload_ns += elapsed_ns(started);
        }
        self.enqueue_unpack(tensor.kind, scratch, input, (width, rows))
    }

    fn matrix_address(
        &mut self,
        model: &Gguf,
        (name, row): (&str, u64),
        info: &Tensor,
        columns: usize,
        rows: usize,
        pipelined: bool,
    ) -> io::Result<*const c_void> {
        let bytes = matrix_bytes(info, columns, rows)?;
        self.weight_address(model, name, row, bytes, info.row_bytes, pipelined)
    }

    pub fn sum_experts(
        &mut self,
        model: &Gguf,
        experts: &[Expert<'_>],
        input: &[f32],
        output: &mut [f32],
        edit_shared: Option<impl FnOnce(&mut [f32])>,
    ) -> io::Result<bool> {
        if self.expert.is_none() {
            return Ok(false);
        }
        self.input.require("input", size_of_val(input))?;
        self.upload_activation(self.input.address, input)?;
        self.sum_routed_experts(model, experts, input.len(), output, edit_shared)
    }

    /// Consume the activation already uploaded by the preceding router matvec.
    pub(crate) fn sum_routed_experts(
        &mut self,
        model: &Gguf,
        experts: &[Expert<'_>],
        input_len: usize,
        output: &mut [f32],
        edit_shared: Option<impl FnOnce(&mut [f32])>,
    ) -> io::Result<bool> {
        let Some(scratch) = &self.expert else {
            return Ok(false);
        };
        let Some((shared, routed)) = experts.split_first() else {
            return Err(io::Error::other("missing shared expert"));
        };
        if experts.len() > scratch.group_size {
            return Err(io::Error::other("expert group exceeds reserved capacity"));
        }
        self.input.require("input", input_len * size_of::<f32>())?;
        let output_bytes = size_of_val(output);
        self.output.require("output", output_bytes)?;
        let shared_output = ExpertOutput {
            rows: output.len(),
            address: self.output.address,
            accumulate: false,
        };
        let (early, partials) =
            if let (Some(partials), Some(cache)) = (&scratch.routed_outputs, &self.routed) {
                let mut mask = 0_usize;
                for (index, expert) in routed.iter().enumerate() {
                    if expert
                        .routed
                        .is_some_and(|(layer, id)| cache.is_resident(layer, id))
                    {
                        mask |= 1 << index;
                    }
                }
                // Only reorder when some hit would otherwise wait behind a miss.
                if mask & mask.wrapping_add(1) == 0 {
                    (0, None)
                } else {
                    let bytes = routed
                        .len()
                        .checked_mul(output_bytes)
                        .ok_or_else(|| io::Error::other("resident-first output size overflow"))?;
                    partials.require("resident-first outputs", bytes)?;
                    (mask, Some(partials.address))
                }
            } else {
                (0, None)
            };
        let routed_output = |index| {
            if let Some(partials) = partials {
                ExpertOutput {
                    address: partials
                        .cast::<u8>()
                        .wrapping_add(index * output_bytes)
                        .cast(),
                    ..shared_output
                }
            } else {
                ExpertOutput {
                    accumulate: true,
                    ..shared_output
                }
            }
        };
        if early != 0
            && let Some(profile) = &mut self.profile
        {
            profile.stats.resident_first_groups += 1;
            profile.stats.resident_first_experts += u64::from(early.count_ones());
        }
        let result = (|| {
            self.enqueue_expert(
                model,
                shared,
                (input_len, shared_output),
                None,
                (routed, early),
            )?;
            if let Some(edit_shared) = edit_shared {
                self.download(output)?;
                edit_shared(output);
                self.upload_activation(self.output.address, output)?;
            }
            if early != 0 {
                for (i, expert) in routed.iter().enumerate() {
                    if early & (1 << i) != 0 {
                        self.enqueue_expert(
                            model,
                            expert,
                            (input_len, routed_output(i)),
                            None,
                            (&[], 0),
                        )?;
                    }
                }
            }
            let mut i = 0;
            while let Some(expert) = routed.get(i) {
                let early_tail = early.checked_shr(i as u32).unwrap_or(0);
                if early_tail & 1 != 0 {
                    i += 1;
                    continue;
                }
                let destination = routed_output(i);
                if destination.accumulate {
                    let count =
                        self.enqueue_resident_batch(model, &routed[i..], input_len, destination)?;
                    if count > 0 {
                        i += count;
                        continue;
                    }
                }
                let prefetched = if expert.routed.is_some()
                    && self.prefetch.as_ref().and_then(Prefetcher::next_route) == expert.routed
                {
                    self.finish_expert_read()?
                } else {
                    None
                };
                self.enqueue_expert(
                    model,
                    expert,
                    (input_len, destination),
                    prefetched,
                    (&routed[i + 1..], early_tail >> 1),
                )?;
                i += 1;
            }
            if let Some(partials) = partials {
                let rows = u32::try_from(output.len()).map_err(io::Error::other)?;
                let experts = u32::try_from(routed.len()).map_err(io::Error::other)?;
                self.launch("sum routed expert outputs in router order", |gpu| unsafe {
                    ds_gpu_sum_routed_outputs(gpu.output.address, partials, rows, experts)
                })?;
            }
            self.download(output)?;
            Ok(true)
        })();
        if result.is_err() {
            while self
                .prefetch
                .as_ref()
                .and_then(Prefetcher::next_route)
                .is_some()
            {
                let _ = self.finish_expert_read();
            }
        }
        result
    }

    fn enqueue_resident_batch(
        &mut self,
        model: &Gguf,
        experts: &[Expert<'_>],
        columns: usize,
        output: ExpertOutput,
    ) -> io::Result<usize> {
        if !self.fused_expert_gate_up {
            return Ok(0);
        }
        let (Some(scratch), Some(cache)) = (&self.expert, &self.routed) else {
            return Ok(0);
        };
        let Some(batch) = &scratch.resident_batch else {
            return Ok(0);
        };
        let names = experts[0].sources.map(|item| item.0);
        let pending = self.prefetch.as_ref().and_then(Prefetcher::next_route);
        let count = experts
            .iter()
            .take(batch.capacity.min(MAX_EXPERT_BATCH))
            .take_while(|expert| {
                expert.sources.map(|item| item.0) == names
                    && expert.routed != pending
                    && expert
                        .routed
                        .is_some_and(|(layer, id)| cache.is_resident(layer, id))
            })
            .count();
        if count < 2 {
            return Ok(0);
        }
        let gate = model.tensor(names[0])?;
        let up = model.tensor(names[1])?;
        let down = model.tensor(names[2])?;
        if gate.kind != up.kind {
            return Ok(0);
        }
        let width = scratch.width;
        let column_count = u32::try_from(columns).map_err(io::Error::other)?;
        let hidden_count = u32::try_from(width).map_err(io::Error::other)?;
        let rows = u32::try_from(output.rows).map_err(io::Error::other)?;
        let expected = [
            matrix_bytes(gate, columns, width)?,
            matrix_bytes(up, columns, width)?,
            matrix_bytes(down, width, output.rows)?,
        ];
        batch.outputs.require(
            "resident expert outputs",
            size_of::<f32>() * output.rows * count,
        )?;
        let (hidden, partials) = (batch.hidden.address, batch.outputs.address);
        let mut items = [ResidentExpert {
            gate: std::ptr::null(),
            up: std::ptr::null(),
            down: std::ptr::null(),
            scale: 0.,
        }; MAX_EXPERT_BATCH];
        for (_index, (item, expert)) in items.iter_mut().zip(&experts[..count]).enumerate() {
            let (layer, id) = expert.routed.expect("resident batch must have a route");
            let claim = self
                .routed
                .as_mut()
                .and_then(|cache| cache.claim(layer, id))
                .filter(|claim| claim.hit && claim.sizes == expected)
                .ok_or_else(|| {
                    io::Error::other("resident expert batch no longer matches its cache slot")
                })?;
            #[cfg(feature = "cuda")]
            let claim = claim.expand(_index)?;
            self.record_expert_claim(claim);
            let [gate, up, down] = claim.addresses.map(|address| address.cast_const());
            *item = ResidentExpert {
                gate,
                up,
                down,
                scale: expert.scale,
            };
        }
        self.start_expert_read(model, (&experts[count..], 0), false)?;
        let wave32 = self.uses_wave32(down.kind, hidden_count, rows);
        self.launch("launch batched expert gate and up", |gpu| unsafe {
            ds_gpu_batched_expert_gate_up(
                gate.kind as u32,
                items.as_ptr(),
                count as u32,
                gpu.input.address,
                hidden,
                hidden_count,
                column_count,
            )
        })?;
        self.launch("launch batched expert down", |_| unsafe {
            ds_gpu_batched_expert_down(
                down.kind as u32,
                items.as_ptr(),
                count as u32,
                hidden,
                partials,
                rows,
                hidden_count,
                wave32,
            )
        })?;
        self.launch("sum resident expert batch in router order", |_| unsafe {
            ds_gpu_sum_routed_outputs(output.address, partials, rows, count as u32)
        })?;
        if let Some(profile) = &mut self.profile {
            profile.stats.fused_expert_gate_up_calls += 1;
            profile.stats.wave32_matvec_calls += u64::from(wave32);
            profile.stats.resident_expert_batches += 1;
            profile.stats.resident_experts_batched += count as u64;
        }
        Ok(count)
    }

    fn record_expert_claim(&mut self, claim: Claim) {
        if let Some(profile) = &mut self.profile {
            if claim.hit {
                profile.stats.routed_cache_hits += 3;
                profile.stats.routed_cache_hit_bytes += claim.sizes.iter().sum::<usize>();
                profile.stats.routed_expert_cache_hits += 1;
            } else {
                profile.stats.routed_cache_misses += 3;
                profile.stats.routed_expert_cache_misses += 1;
                let route = claim.route();
                if !self
                    .host_experts
                    .as_ref()
                    .is_some_and(|h| h.contains(route))
                {
                    let bytes = claim.sizes.iter().sum::<usize>();
                    if profile.cold_routes.insert(route) {
                        profile.stats.first_cold_experts += 1;
                        profile.stats.first_cold_expert_bytes += bytes;
                    } else {
                        profile.stats.repeat_cold_experts += 1;
                        profile.stats.repeat_cold_expert_bytes += bytes;
                    }
                }
            }
        }
    }

    fn enqueue_expert(
        &mut self,
        model: &Gguf,
        expert: &Expert<'_>,
        geometry: (usize, ExpertOutput),
        prefetched: Option<ReadyExpert>,
        next: (&[Expert<'_>], usize),
    ) -> io::Result<()> {
        let Expert {
            sources,
            routed,
            scale,
        } = *expert;
        let claim = routed.and_then(|(layer, expert)| self.routed.as_mut()?.claim(layer, expert));
        #[cfg(feature = "cuda")]
        let claim = claim.map(|c| c.expand(0)).transpose()?;
        if let Some(claim) = claim {
            self.record_expert_claim(claim);
        }
        let mut loaded = None;
        let result = (|| {
            if let (Some(ready), Some(claim)) = (prefetched, claim)
                && !claim.hit
                && routed == Some(ready.route)
                && claim.sizes == ready.sizes
            {
                loaded = Some(self.upload_prefetched_expert(ready, claim)?);
            }
            self.start_expert_read(model, next, false)?;
            self.compute_expert(model, sources, claim, loaded, scale, geometry)
        })();
        if result.is_err()
            && let (Some(reader), Some(upload)) = (&mut self.prefetch, loaded)
        {
            let _ = reader.wait_for_upload(upload);
        }
        if let (Some(claim), Some(cache)) = (claim, &mut self.routed) {
            cache.complete(claim, result.is_ok());
        }
        result
    }

    pub(crate) fn reset_routed_suffix(&mut self, first: usize) {
        if let Some(cache) = self.routed.as_mut() {
            cache.reset_suffix(first);
        }
    }

    #[cfg(feature = "hip")]
    pub(crate) fn set_route_decode(&mut self, decoding: bool) {
        if let Some(cache) = &mut self.routed {
            cache.set_decode(decoding);
        }
    }

    pub(crate) fn enable_route_history(&mut self) -> io::Result<()> {
        self.routed
            .as_mut()
            .ok_or_else(|| io::Error::other("route history requires a routed cache"))?
            .enable_history();
        Ok(())
    }
    pub(crate) fn look_ahead(&mut self, model: &Gguf, plan: &[Expert<'_>]) -> io::Result<()> {
        #[cfg(feature = "cuda")]
        if let Some(reader) = &mut self.direct {
            reader.drain();
            self.start_direct_reads(model, &mut plan.iter())?;
            self.predictions += self.direct.as_mut().unwrap().mark_predicted();
            return Ok(());
        }
        // A cancelled window may have left unconsumed predictions.
        while self.finish_expert_read()?.is_some() {}
        self.start_expert_read(model, (plan, 0), true)?;
        if let Some(reader) = &mut self.prefetch {
            self.predictions += reader.mark_predicted();
        }
        Ok(())
    }
    fn start_expert_read(
        &mut self,
        model: &Gguf,
        (remaining, early): (&[Expert<'_>], usize),
        streaming: bool,
    ) -> io::Result<()> {
        let read_pool = self.cpu_worker_pool.as_ref().filter(|_| {
            self.parallel_weight_reads && !self.prefetch.as_ref().is_some_and(|r| r.io_uring)
        });
        let (Some(reader), Some(cache)) = (&mut self.prefetch, &self.routed) else {
            return Ok(());
        };
        if let Some(pressure) = &mut reader.pressure {
            pressure.refresh(self.profile.as_mut().map(|p| &mut p.stats));
        }
        // An expert previously resident in VRAM can be evicted by an earlier
        // miss. Leave that new miss on demand when it precedes the queued reads.
        let start = if let Some(last) = reader.last_route() {
            let Some(index) = remaining
                .iter()
                .position(|expert| expert.routed == Some(last))
            else {
                return Ok(());
            };
            index + 1
        } else {
            0
        };
        for (index, expert) in remaining.iter().enumerate().skip(start) {
            if reader.queue_full(streaming) {
                break;
            }
            if early.checked_shr(index as u32).unwrap_or(0) & 1 != 0 {
                continue;
            }
            let Some((layer, id)) = expert.routed else {
                continue;
            };
            if self
                .iq_tier
                .as_ref()
                .is_some_and(|t| t.contains((layer, id)))
                || reader.has_route((layer, id))
                || self
                    .host_experts
                    .as_ref()
                    .is_some_and(|h| h.contains((layer, id)))
            {
                continue;
            }
            let Some([gate_bytes, up_bytes, down_bytes]) = cache.missing_sizes(layer, id) else {
                continue;
            };
            let [gate, up, down] = expert.sources;
            let reads = [
                model.row_read(gate.0, gate.1, gate_bytes)?,
                model.row_read(up.0, up.1, up_bytes)?,
                model.row_read(down.0, down.1, down_bytes)?,
            ];
            if !reader.start(
                (layer, id),
                reads,
                self.profile.is_some(),
                read_pool.cloned(),
                streaming,
            )? {
                break;
            }
        }
        Ok(())
    }

    fn finish_expert_read(&mut self) -> io::Result<Option<ReadyExpert>> {
        let Some(reader) = &mut self.prefetch else {
            return Ok(None);
        };
        let started = (self.profile.is_some() || self.read_wait_ns.is_some()).then(Instant::now);
        let ready = reader.finish()?;
        if let (Some(total), Some(start)) = (&mut self.read_wait_ns, started) {
            *total += elapsed_ns(start);
        }
        if let (Some(ready), Some(profile), Some(started)) = (&ready, &mut self.profile, started) {
            let bytes = ready.sizes.iter().sum::<usize>();
            profile.stats.expert_read_ahead_bytes += bytes;
            profile.stats.io_uring_reads += ready.stats.reads;
            profile.stats.io_uring_fixed_reads += ready.stats.fixed_reads;
            profile.stats.io_uring_cache_samples += ready.stats.cache_samples;
            profile.stats.io_uring_cached_pages += ready.stats.cached_pages;
            profile.stats.io_uring_recent_evictions += ready.stats.recent_evictions;
            profile.stats.io_uring_mirror_pages += ready.stats.mirror_pages;

            profile.stats.io_uring_nowait_bytes += ready.stats.nowait_bytes;
            profile.stats.io_uring_mirror_bytes += ready.stats.mirror_bytes;
            profile.stats.io_uring_fallback_bytes += ready.stats.fallback_bytes;
            profile.stats.expert_read_ahead_wait_ns += elapsed_ns(started);
            profile.stats.weight_read_ns += ready.read_ns;
            profile.stats.weight_read_bytes += bytes;
            profile.stats.weight_read_calls += ready.sizes.len() as u64;
        }
        Ok(ready)
    }

    fn upload_prefetched_expert(
        &mut self,
        ready: ReadyExpert,
        claim: Claim,
    ) -> io::Result<PrefetchedUpload> {
        let started = self.profile.is_some().then(Instant::now);
        let stream = self
            .pipeline
            .as_ref()
            .filter(|_| claim.copy_safe)
            .and_then(Pipeline::copy_stream);
        self.prefetch
            .as_mut()
            .expect("prefetched expert has a reader")
            .upload(ready.slot, claim.addresses, claim.sizes, stream)?;
        if let (Some(profile), Some(started)) = (&mut self.profile, started) {
            let bytes = claim.sizes.iter().sum::<usize>();
            profile.stats.expert_read_ahead_hits += 1;
            profile.stats.async_weight_enqueue_ns += elapsed_ns(started);
            profile.stats.async_weight_upload_bytes += bytes;
            if stream.is_some() {
                profile.stats.separate_weight_upload_bytes += bytes;
            }
        }
        Ok(PrefetchedUpload {
            slot: ready.slot,
            separate: stream.is_some(),
        })
    }

    fn compute_expert(
        &mut self,
        model: &Gguf,
        sources: [(&str, u64); 3],
        mut claim: Option<Claim>,
        loaded: Option<PrefetchedUpload>,
        scale: f32,
        (input_len, output): (usize, ExpertOutput),
    ) -> io::Result<()> {
        let scratch = self.expert.as_ref().expect("expert scratch");
        let (gate, width) = (scratch.gate.address, scratch.width);
        let [gate_source, up_source, down] = sources;
        let hidden_sources = [gate_source, up_source];
        if !self.fused_expert_hidden(model, hidden_sources, claim, scale, (input_len, width))? {
            // Keep the same kernels as a disk miss. Only the local view of
            // the slot becomes ready; enqueue_expert completes the real claim.
            if loaded.is_none()
                && let Some(slot) = claim.as_mut()
                && !slot.hit
                && self.upload_host_expert(slot.route(), *slot)?
            {
                slot.hit = true;
            }
            self.expert_hidden(
                model,
                hidden_sources,
                claim,
                loaded,
                scale,
                (input_len, width),
            )?;
        }
        let tensor = model.tensor(down.0)?;
        let address = self.expert_matrix(
            model,
            down,
            (width, output.rows),
            claim.map(|c| (c, 2)),
            loaded,
        )?;
        self.matvec(
            tensor.kind,
            address,
            gate,
            output.address,
            (width, output.rows, output.accumulate),
        )
    }

    fn expert_hidden(
        &mut self,
        model: &Gguf,
        sources: [(&str, u64); 2],
        claim: Option<Claim>,
        loaded: Option<PrefetchedUpload>,
        scale: f32,
        dimensions: (usize, usize),
    ) -> io::Result<()> {
        let scratch = self.expert.as_ref().expect("expert scratch");
        let (gate, up) = (scratch.gate.address, scratch.up.address);
        let (input_len, width) = dimensions;
        for (part, (source, destination)) in sources.into_iter().zip([gate, up]).enumerate() {
            let tensor = model.tensor(source.0)?;
            let address =
                self.expert_matrix(model, source, dimensions, claim.map(|c| (c, part)), loaded)?;
            self.matvec(
                tensor.kind,
                address,
                self.input.address,
                destination,
                (input_len, width, false),
            )?;
        }
        let count = u32::try_from(width).map_err(io::Error::other)?;
        self.launch("launch expert activation", |_| unsafe {
            ds_gpu_gated_activation(gate, up, count, scale)
        })
    }

    fn fused_expert_hidden(
        &mut self,
        model: &Gguf,
        [gate, up]: [(&str, u64); 2],
        claim: Option<Claim>,
        scale: f32,
        (columns, rows): (usize, usize),
    ) -> io::Result<bool> {
        if !self.fused_expert_gate_up || claim.is_some_and(|claim| !claim.hit) {
            return Ok(false);
        }
        let gate_info = model.tensor(gate.0)?;
        let up_info = model.tensor(up.0)?;
        if gate_info.kind != up_info.kind {
            return Ok(false);
        }
        let gate_bytes = matrix_bytes(gate_info, columns, rows)?;
        let up_bytes = matrix_bytes(up_info, columns, rows)?;
        let (gate_address, up_address) = if let Some(claim) = claim {
            if claim.sizes[..2] != [gate_bytes, up_bytes] {
                return Err(io::Error::other(
                    "expert matrix size does not match its cache slot",
                ));
            }
            (
                claim.addresses[0].cast_const(),
                claim.addresses[1].cast_const(),
            )
        } else {
            let Some(resident) = &self.resident else {
                return Ok(false);
            };
            let (Some(gate), Some(up)) = (
                resident.address(gate.0, gate.1, gate_info.row_bytes, gate_bytes),
                resident.address(up.0, up.1, up_info.row_bytes, up_bytes),
            ) else {
                return Ok(false);
            };
            if let Some(profile) = &mut self.profile {
                profile.stats.resident_weight_calls += 2;
                profile.stats.resident_weight_bytes += gate_bytes + up_bytes;
            }
            (gate, up)
        };
        let rows = u32::try_from(rows).map_err(io::Error::other)?;
        let columns = u32::try_from(columns).map_err(io::Error::other)?;
        let hidden = self.expert.as_ref().expect("expert scratch").gate.address;
        self.launch("launch fused expert gate and up", |gpu| unsafe {
            ds_gpu_fused_expert_gate_up(
                gate_info.kind as u32,
                gate_address,
                up_address,
                gpu.input.address,
                hidden,
                rows,
                columns,
                scale,
            )
        })?;
        if let Some(profile) = &mut self.profile {
            profile.stats.fused_expert_gate_up_calls += 1;
        }
        Ok(true)
    }

    fn expert_matrix(
        &mut self,
        model: &Gguf,
        source: (&str, u64),
        (columns, rows): (usize, usize),
        cached: Option<(Claim, usize)>,
        loaded: Option<PrefetchedUpload>,
    ) -> io::Result<*const c_void> {
        let tensor = model.tensor(source.0)?;
        if let Some((claim, part)) = cached {
            let bytes = matrix_bytes(tensor, columns, rows)?;
            if bytes != claim.sizes[part] {
                return Err(io::Error::other(
                    "expert matrix size does not match its cache slot",
                ));
            }
            let address = claim.addresses[part];
            if let Some(loaded) = loaded {
                self.prefetch
                    .as_ref()
                    .expect("prefetched expert has a reader")
                    .wait_part(loaded, part)?;
            } else if !claim.hit {
                self.upload_weight(model, source, bytes, true, address, claim.copy_safe)?;
            }
            Ok(address)
        } else {
            self.matrix_address(model, source, tensor, columns, rows, true)
        }
    }

    pub(crate) fn expert_storage(&self, layer: usize, id: usize) -> ExpertStorage {
        self.routed
            .as_ref()
            .map_or(ExpertStorage::Missing, |r| r.storage_kind(layer, id))
    }

    pub(crate) fn cached_route(&self, layer: usize, id: usize) -> bool {
        self.routed
            .as_ref()
            .is_some_and(|cache| cache.is_resident(layer, id))
    }
    pub(crate) fn can_refresh(&self, layer: usize, count: usize) -> bool {
        self.routed
            .as_ref()
            .is_some_and(|cache| cache.claimable_slots(layer) > 0)
            && self
                .host_experts
                .as_ref()
                .is_some_and(|host| (0..count).all(|id| host.contains((layer, id))))
    }
    pub(crate) fn refresh_route(&mut self, layer: usize, id: usize) -> io::Result<()> {
        let Some(claim) = self
            .routed
            .as_mut()
            .and_then(|cache| cache.claim(layer, id))
        else {
            return Ok(());
        };
        if claim.hit {
            return Ok(());
        }
        let result = self.upload_host_expert((layer, id), claim);
        self.routed
            .as_mut()
            .unwrap()
            .complete(claim, matches!(result, Ok(true)));
        result.map(|_| ())
    }
    fn upload_host_expert(&mut self, route: (usize, usize), claim: Claim) -> io::Result<bool> {
        let Some(host) = &self.host_experts else {
            return Ok(false);
        };
        let stream = self
            .pipeline
            .as_ref()
            .and_then(Pipeline::copy_stream)
            .filter(|_| claim.copy_safe);
        let started = self.profile.is_some().then(Instant::now);
        let uploaded = host.upload(route, claim.addresses, claim.sizes, stream)?;
        if uploaded && let (Some(profile), Some(started)) = (&mut self.profile, started) {
            profile.stats.async_weight_enqueue_ns += elapsed_ns(started);
            Self::record_host_expert_upload(&mut profile.stats, claim, stream.is_some());
        }
        Ok(uploaded)
    }

    fn record_host_expert_upload(stats: &mut GpuProfile, claim: Claim, separate_stream: bool) {
        let bytes = claim.sizes.iter().sum::<usize>();
        stats.host_expert_cache_hits += 1;
        stats.host_expert_cache_hit_bytes += bytes;
        stats.async_weight_upload_bytes += bytes;
        if separate_stream {
            stats.separate_weight_upload_bytes += bytes;
        }
    }

    fn weight_address(
        &mut self,
        model: &Gguf,
        name: &str,
        row: u64,
        bytes: usize,
        row_bytes: u64,
        pipelined: bool,
    ) -> io::Result<*const c_void> {
        if let Some(address) = self
            .resident
            .as_ref()
            .and_then(|resident| resident.address(name, row, row_bytes, bytes))
        {
            if let Some(profile) = &mut self.profile {
                profile.stats.resident_weight_calls += 1;
                profile.stats.resident_weight_bytes += bytes;
            }
            return Ok(address);
        }
        let address = self.weights.address;
        self.upload_weight(model, (name, row), bytes, pipelined, address, false)?;
        Ok(address)
    }

    fn upload_weight(
        &mut self,
        model: &Gguf,
        (name, row): (&str, u64),
        bytes: usize,
        pipelined: bool,
        address: *mut c_void,
        copy_safe: bool,
    ) -> io::Result<()> {
        self.weights.require("weights", bytes)?;
        let mut pinned = self
            .pipeline
            .as_mut()
            .filter(|_| pipelined)
            .and_then(|p| p.next(bytes, copy_safe));
        let packed = if let Some((slot, _)) = &mut pinned {
            let started = self.profile.is_some().then(Instant::now);
            let data = slot.prepare(bytes)?;
            if let (Some(profile), Some(started)) = (&mut self.profile, started) {
                profile.stats.pinned_buffer_wait_ns += elapsed_ns(started);
            }
            data
        } else {
            if self.staging.len() < bytes {
                self.staging.resize(bytes, 0);
            }
            &mut self.staging[..bytes]
        };
        let read_started = self.profile.is_some().then(Instant::now);
        let parallel = self
            .cpu_worker_pool
            .as_deref()
            .filter(|_| self.parallel_weight_reads && bytes >= 2 << 20);
        if let Some(pool) = parallel {
            model.read_rows_parallel(name, row, packed, pool)?;
        } else {
            model.read_rows(name, row, packed)?;
        }
        if let (Some(profile), Some(started)) = (&mut self.profile, read_started) {
            profile.stats.parallel_weight_read_calls += u64::from(parallel.is_some());
            profile.stats.weight_read_ns += elapsed_ns(started);
            profile.stats.weight_read_bytes += bytes;
            profile.stats.weight_read_calls += 1;
        }
        let packed = packed.as_ptr();
        let upload_started = self.profile.is_some().then(Instant::now);
        let upload = if let Some((slot, stream)) = &mut pinned {
            slot.upload(address, bytes, *stream)
        } else {
            check("upload packed weights", unsafe {
                ds_gpu_upload(address, packed.cast(), bytes)
            })
        };
        upload?;
        if let (Some(profile), Some(started)) = (&mut self.profile, upload_started) {
            if let Some((_, stream)) = pinned {
                profile.stats.async_weight_enqueue_ns += elapsed_ns(started);
                profile.stats.async_weight_upload_bytes += bytes;
                if stream.is_some() {
                    profile.stats.separate_weight_upload_bytes += bytes;
                }
            } else {
                profile.stats.weight_upload_ns += elapsed_ns(started);
            }
        }
        Ok(())
    }

    fn upload_activation(&mut self, destination: *mut c_void, input: &[f32]) -> io::Result<()> {
        self.upload_values(destination, input)
    }

    fn upload_values<T: Copy>(&mut self, destination: *mut c_void, input: &[T]) -> io::Result<()> {
        let input_bytes = size_of_val(input);
        let upload_started = self.profile.is_some().then(Instant::now);
        check("upload activation", unsafe {
            ds_gpu_upload(destination, input.as_ptr().cast(), input_bytes)
        })?;
        if let (Some(profile), Some(started)) = (&mut self.profile, upload_started) {
            profile.stats.activation_upload_ns += elapsed_ns(started);
            profile.stats.activation_upload_bytes += input_bytes;
        }
        Ok(())
    }

    fn uses_wave32(&self, kind: TensorType, columns: u32, rows: u32) -> bool {
        self.wave32
            .iter()
            .any(|config| (columns, rows) == config.shape && config.kinds.contains(&kind))
    }

    fn matvec(
        &mut self,
        kind: TensorType,
        weights: *const c_void,
        input: *const c_void,
        output: *mut c_void,
        (columns, rows, accumulate): (usize, usize, bool),
    ) -> io::Result<()> {
        let columns = u32::try_from(columns).map_err(io::Error::other)?;
        let rows = u32::try_from(rows).map_err(io::Error::other)?;
        #[cfg(feature = "hip")]
        if self.uses_wave32(kind, columns, rows) {
            self.launch("launch wave32 packed matvec", |_| unsafe {
                ds_gpu_matvec_wave32(
                    kind as u32,
                    weights,
                    input,
                    output,
                    rows,
                    columns,
                    accumulate,
                )
            })?;
            if let Some(profile) = &mut self.profile {
                profile.stats.wave32_matvec_calls += 1;
            }
            return Ok(());
        }
        let kernel = if accumulate {
            ds_gpu_matvec_accumulate
        } else {
            ds_gpu_matvec
        };
        self.launch("launch packed matvec", |_| unsafe {
            kernel(kind as u32, weights, input, output, rows, columns)
        })
    }

    fn launch(
        &mut self,
        operation: &'static str,
        launch: impl FnOnce(&Self) -> i32,
    ) -> io::Result<()> {
        let started = self.profile.is_some().then(Instant::now);
        if let Some(profile) = &self.profile {
            let (event, _, _) = profile
                .kernels
                .get(profile.pending)
                .ok_or_else(|| io::Error::other("GPU profiling capacity exceeded"))?;
            event.record()?;
        }
        check(operation, launch(self))?;
        if let (Some(profile), Some(started)) = (&mut self.profile, started) {
            profile.kernels[profile.pending].1.record()?;
            profile.kernels[profile.pending].2 = operation;
            profile.pending += 1;
            profile.stats.launch_and_download_ns += elapsed_ns(started);
        }
        Ok(())
    }

    pub(crate) fn download(&mut self, output: &mut [f32]) -> io::Result<()> {
        self.output.require("output", size_of_val(output))?;
        self.download_bytes(
            self.output.address,
            output.as_mut_ptr().cast(),
            size_of_val(output),
        )
    }

    fn download_bytes(
        &mut self,
        source: *const c_void,
        destination: *mut c_void,
        output_bytes: usize,
    ) -> io::Result<()> {
        let started = self.profile.is_some().then(Instant::now);
        check("download packed GPU result", unsafe {
            ds_gpu_download(destination, source, output_bytes)
        })?;
        if let Some(cache) = &mut self.routed {
            cache.compute_completed();
        }
        if let (Some(profile), Some(started)) = (&mut self.profile, started) {
            profile.stats.launch_and_download_ns += elapsed_ns(started);
            let kernels = std::mem::take(&mut profile.pending);
            // The router download completes both streams. Measure the intersection
            // of the gate kernel and down-copy interval without another sync.
            #[cfg(feature = "hip")]
            if let Some(index) = profile.split_gate.take().filter(|&i| i < kernels)
                && let Some(host) = &self.host_experts
            {
                let [gate, down] = host.batch_events();
                let (start, stop, _) = &profile.kernels[index];
                let elapsed = |end: &Event| {
                    let mut ms = 0.;
                    let status = unsafe { ds_gpu_event_elapsed(&mut ms, gate.0, end.0) };
                    (status == 0).then_some(f64::from(ms))
                };
                if let (Some(a), Some(b), Some(c)) = (elapsed(start), elapsed(stop), elapsed(down))
                {
                    profile.stats.gate_copy_overlap_ms += (b.min(c) - a).max(0.);
                }
            }
            for (start, stop, operation) in &profile.kernels[..kernels] {
                let mut ms = 0.0;
                check("measure GPU profiling event", unsafe {
                    ds_gpu_event_elapsed(&mut ms, start.0, stop.0)
                })?;
                profile.stats.kernel_device_ms += f64::from(ms);
                *profile
                    .stats
                    .kernel_ms_by_operation
                    .entry(operation)
                    .or_default() += f64::from(ms);
            }
            profile.stats.kernel_calls += kernels as u64;
            profile.stats.download_bytes += output_bytes;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires the configured GPU"]
    fn iq4_nl_unpacks_both_halves_and_row_strides() -> io::Result<()> {
        let levels = [
            -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
        ];
        let mut packed = Vec::new();
        let mut expected = Vec::new();
        for (half, scale) in [(0x3c00u16, 1.0f32), (0xb800, -0.5), (0x4000, 2.), (0, 0.)] {
            packed.extend(half.to_le_bytes());
            packed.extend((0..16u8).map(|i| i | ((15 - i) << 4)));
            expected.extend(
                levels
                    .iter()
                    .chain(levels.iter().rev())
                    .map(|&v| v as f32 * scale),
            );
        }
        let (elements, bytes) = TensorType::Iq4Nl.block();
        assert_eq!((elements, bytes), (32, 18));
        let input = Buffer::new(packed.len())?;
        let output = Buffer::new(expected.len() * 4)?;
        let mut result = vec![0f32; expected.len()];
        unsafe {
            check(
                "upload IQ4_NL",
                ds_gpu_upload(input.address, packed.as_ptr().cast(), packed.len()),
            )?;
            check(
                "unpack IQ4_NL",
                ds_gpu_unpack_rows(
                    TensorType::Iq4Nl as u32,
                    input.address,
                    output.address,
                    64,
                    2,
                ),
            )?;
            check(
                "read IQ4_NL",
                ds_gpu_download(result.as_mut_ptr().cast(), output.address, output.bytes),
            )?;
        }
        assert_eq!(result, expected);
        Ok(())
    }

    #[cfg(feature = "hip")]
    #[test]
    #[ignore = "requires HIP"]
    fn short_f16_projection_matches_generic_reduction() -> io::Result<()> {
        const WIDTH: usize = 256;
        const ROWS: usize = 4096;
        let mut seed = 9u32;
        let data: Vec<u16> = (0..(ROWS + 1) * WIDTH)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let bits = (seed >> 16) as u16;
                if bits & 0x7c00 == 0x7c00 { 0 } else { bits }
            })
            .collect();
        let input: Vec<f32> = (0..WIDTH)
            .map(|i| ((i * 17 % 197) as f32 - 97.) * 0.0017)
            .collect();
        let weights = Buffer::new(size_of_val(data.as_slice()))?;
        check("upload F16 weights", unsafe {
            ds_gpu_upload(weights.address, data.as_ptr().cast(), weights.bytes)
        })?;
        let mut gpu = PackedMatvec::new(4, WIDTH, ROWS + 1)?;
        gpu.upload_activation(gpu.input.address, &input)?;
        let mut run = |rows: usize| -> io::Result<Vec<u32>> {
            gpu.upload_activation(gpu.output.address, &vec![f32::NAN; rows])?;
            gpu.matvec(
                TensorType::F16,
                weights.address,
                gpu.input.address,
                gpu.output.address,
                (WIDTH, rows, false),
            )?;
            let mut output = vec![0.0f32; rows];
            gpu.download(&mut output)?;
            Ok(output.into_iter().map(f32::to_bits).collect())
        };
        // An extra row forces the generic block reduction.
        let expected = run(ROWS + 1)?;
        assert_eq!(run(ROWS)?, expected[..ROWS]);
        #[cfg(feature = "hip")]
        {
            gpu.upload_activation(gpu.output.address, &vec![f32::NAN; ROWS])?;
            check("inline F16 projection", unsafe {
                ds_gpu_inline_f16_256(
                    weights.address,
                    input.as_ptr(),
                    gpu.output.address,
                    ROWS as u32,
                )
            })?;
            let mut output = vec![0.0f32; ROWS];
            gpu.download(&mut output)?;
            assert!(
                output
                    .iter()
                    .map(|x| x.to_bits())
                    .eq(expected[..ROWS].iter().copied())
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires the configured GPU"]
    fn host_f16_decoding_matches_the_gpu() -> io::Result<()> {
        const VALUES: usize = 1 << 16;
        const WIDTH: usize = 256;
        let packed: Vec<u8> = (0..=u16::MAX).flat_map(u16::to_le_bytes).collect();
        let weights = Buffer::new(packed.len())?;
        let mut gpu = PackedMatvec::new(4, WIDTH, VALUES)?;
        check("upload binary16 test weights", unsafe {
            ds_gpu_upload(weights.address, packed.as_ptr().cast(), packed.len())
        })?;
        gpu.enqueue_unpack(
            TensorType::F16,
            weights.address,
            gpu.output.address,
            (WIDTH, VALUES / WIDTH),
        )?;
        let mut actual = vec![0.0; VALUES];
        gpu.download(&mut actual)?;
        for (bits, result) in (0..=u16::MAX).zip(actual) {
            let expected = crate::gguf::decode_f16(bits);
            if expected.is_nan() {
                assert!(result.is_nan(), "binary16 {bits:#06x}");
            } else {
                assert_eq!(result.to_bits(), expected.to_bits(), "binary16 {bits:#06x}");
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires the configured GPU"]
    fn gpu_shared_q8_projection_matches_individual_inputs_bitwise() -> io::Result<()> {
        const COLUMNS: usize = 768;
        const ROWS: usize = 2051;
        const BATCH: usize = 6;
        let inputs: Vec<f32> = (0..COLUMNS * BATCH)
            .map(|i| ((i * 19 % 131) as f32 - 65.0) * 0.007)
            .collect();
        let mut gpu = PackedMatvec::new(4, inputs.len(), ROWS * (BATCH + 1))?;
        gpu.reserve_dense_q8_input(inputs.len())?;
        gpu.pack_dense_q8_rows(&inputs)?;
        let packed = gpu.dense_q8_input.as_ref().unwrap().address;
        for (kind, block_bytes, block_columns) in
            [(TensorType::Q8_0, 34, 32), (TensorType::Q4K, 144, 256)]
        {
            let mut data: Vec<u8> = (0..ROWS * (COLUMNS / block_columns) * block_bytes)
                .map(|i| (i * 31 + i / 17) as u8)
                .collect();
            for block in data.chunks_exact_mut(block_bytes) {
                block[..2].copy_from_slice(&0x2890u16.to_le_bytes());
                if kind == TensorType::Q4K {
                    block[2..4].copy_from_slice(&0x2290u16.to_le_bytes());
                }
            }
            let weights = Buffer::new(data.len())?;
            check("upload shared Q8_1 test weights", unsafe {
                ds_gpu_upload(weights.address, data.as_ptr().cast(), data.len())
            })?;
            for row in 0..BATCH {
                check("project single Q8_1 row", unsafe {
                    ds_gpu_grouped_dense_q8(
                        kind as u32,
                        weights.address,
                        packed
                            .cast::<u8>()
                            .wrapping_add(row * COLUMNS / 32 * 36)
                            .cast(),
                        gpu.output.at(row * ROWS * size_of::<f32>()),
                        ROWS as u32,
                        COLUMNS as u32,
                        1,
                    )
                })?;
            }
            let mut expected = [0.0f32; ROWS * BATCH];
            gpu.download(&mut expected)?;
            for count in 1..=BATCH {
                let mut actual = vec![f32::NAN; ROWS * (BATCH + 1)];
                gpu.upload_activation(gpu.output.address, &actual)?;
                check("project shared Q8_1 batch", unsafe {
                    ds_gpu_shared_dense_q8(
                        kind as u32,
                        weights.address,
                        packed,
                        gpu.output.address,
                        ROWS as u32,
                        COLUMNS as u32,
                        count as u32,
                    )
                })?;
                gpu.download(&mut actual)?;
                let (written, tail) = actual.split_at(ROWS * count);
                assert!(tail.iter().all(|x| x.is_nan()));
                for (value, reference) in written.iter().zip(&expected) {
                    assert_eq!(
                        value.to_bits(),
                        reference.to_bits(),
                        "{kind:?} batch {count}"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires the configured GPU"]
    fn gpu_batched_bf16_projection_preserves_individual_rows_bitwise() -> io::Result<()> {
        for (rows, columns, batches) in [
            (24, 513, 2),
            (24, 20480, 1),
            (24, 20480, 2),
            (24, 20480, 5),
            (24, 20480, 12),
            (24, 20480, 13),
            (24, 20480, 32),
            (24, 20480, 35),
            (24, 20480, 48),
            (24, 20480, 49),
            (24, 20480, 131),
            (4096, 1280, 5),
            (512, 5120, 4),
            (512, 5120, 33),
            (32, 5120, 17),
            (384, 5120, 2),
            (384, 5120, 5),
            (384, 5120, 131),
        ] {
            let weights: Vec<u16> = (0..columns * rows)
                .map(|i| {
                    let weight = ((i * 13 % 113) as f32 - 56.0) * 0.0013;
                    (weight.to_bits() >> 16) as u16
                })
                .collect();
            let inputs: Vec<f32> = (0..columns * batches)
                .map(|i| ((i * 43 % 137) as f32 - 68.0) * 0.0019)
                .collect();
            let weight_device = Buffer::new(size_of_val(weights.as_slice()))?;
            let input_device = Buffer::new(size_of_val(inputs.as_slice()))?;
            let output = Buffer::new(rows * batches * size_of::<f32>())?;
            check("upload batched BF16 test weights", unsafe {
                ds_gpu_upload(
                    weight_device.address,
                    weights.as_ptr().cast(),
                    weight_device.bytes,
                )
            })?;
            check("upload batched BF16 test inputs", unsafe {
                ds_gpu_upload(
                    input_device.address,
                    inputs.as_ptr().cast(),
                    input_device.bytes,
                )
            })?;
            for index in 0..batches {
                check("project one BF16 test row", unsafe {
                    ds_gpu_matvec(
                        TensorType::Bf16 as u32,
                        weight_device.address,
                        input_device.at(index * columns * size_of::<f32>()),
                        output.at(index * rows * size_of::<f32>()),
                        rows as u32,
                        columns as u32,
                    )
                })?;
            }
            let mut expected = vec![0.0f32; rows * batches];
            check("download single BF16 test projections", unsafe {
                ds_gpu_download(expected.as_mut_ptr().cast(), output.address, output.bytes)
            })?;
            // Poison the reference buffer so an unwritten partial tile fails.
            let empty = vec![f32::NAN; rows * batches];
            check("clear BF16 test output", unsafe {
                ds_gpu_upload(output.address, empty.as_ptr().cast(), output.bytes)
            })?;
            check("project BF16 test rows together", unsafe {
                ds_gpu_batched_bf16_matvec(
                    weight_device.address,
                    input_device.address,
                    output.address,
                    rows as u32,
                    columns as u32,
                    batches as u32,
                )
            })?;
            let mut actual = vec![0.0f32; rows * batches];
            check("download batched BF16 test projections", unsafe {
                ds_gpu_download(actual.as_mut_ptr().cast(), output.address, output.bytes)
            })?;
            assert!(
                expected
                    .iter()
                    .zip(actual)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires the configured GPU"]
    fn gpu_greedy_preserves_ties_and_detects_invalid_scores() -> io::Result<()> {
        check_greedy_scores::<19_857>()?;
        check_greedy_scores::<129_280>()
    }

    fn check_greedy_scores<const ROWS: usize>() -> io::Result<()> {
        let mut logits = PackedMatvec::new(4, 4096, 2 * ROWS)?;
        let mut correction = PackedMatvec::new(4, 512, ROWS)?;
        let (mut scores, mut bias) = (vec![-9.0; ROWS], vec![0.0; ROWS]);
        let mut select = |scores: &[f32], bias: Option<&[f32]>| {
            logits.upload_activation(logits.output.address, scores)?;
            if let Some(bias) = bias {
                correction.upload_activation(correction.output.address, bias)?;
                correction.greedy_output(Some(&logits), ROWS)
            } else {
                logits.greedy_output(None, ROWS)
            }
        };

        scores[73] = -1.0;
        scores[ROWS - 1] = -3.0;
        bias[ROWS - 1] = 2.0;
        assert_eq!(select(&scores, Some(&bias))?, 73);

        bias[ROWS - 1] = 4.0;
        assert_eq!(select(&scores, Some(&bias))?, (ROWS - 1) as u32);
        assert_eq!(select(&scores, None)?, 73);

        scores[73] = -0.0;
        bias[73] = -0.0;
        scores[ROWS - 1] = 0.0;
        bias[ROWS - 1] = 0.0;
        assert_eq!(select(&scores, Some(&bias))?, 73);
        assert_eq!(select(&scores, None)?, 73);
        bias[ROWS - 1] = f32::from_bits(1);
        assert_eq!(select(&scores, Some(&bias))?, (ROWS - 1) as u32);
        scores[ROWS - 1] = f32::from_bits(1);
        assert_eq!(select(&scores, None)?, (ROWS - 1) as u32);

        scores[2] = f32::MAX;
        bias[2] = f32::MAX;
        assert!(select(&scores, Some(&bias)).is_err());
        scores[2] = f32::NAN;
        assert!(select(&scores, Some(&bias)).is_err());
        assert!(select(&scores, None).is_err());

        scores.fill(-9.0);
        scores[193] = 5.0;
        bias.fill(0.0);
        logits.upload_activation(logits.output.at(ROWS * size_of::<f32>()), &scores)?;
        correction.upload_activation(correction.output.address, &bias)?;
        assert_eq!(correction.greedy_output_row(Some((&logits, 1)), ROWS)?, 193);
        let mut picks = [0; 2];
        logits.greedy_projected_rows(ROWS, &mut picks)?;
        assert_eq!(picks, [u32::MAX, 193]);
        assert!(logits.greedy_projected_rows(ROWS, &mut [0; 3]).is_err());
        assert!(
            correction
                .greedy_output_row(Some((&logits, 2)), ROWS)
                .is_err()
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires the configured GPU"]
    fn gpu_router_batches_odd_windows_without_changing_the_scalar_results() -> io::Result<()> {
        check_router_window::<512>(3)?;
        check_router_window::<5120>(513)?;
        check_router_window::<512>(131)
    }

    fn check_router_window<const COLUMNS: usize>(tokens: usize) -> io::Result<()> {
        const EXPERTS: usize = 8;
        const TOP: usize = 2;
        let matrix: Vec<_> = (0..EXPERTS * COLUMNS)
            .map(|i| ((i * 57 % 113) as f32 - 56.0) * 0.007)
            .collect();
        let rows: Vec<_> = (0..tokens * COLUMNS)
            .map(|i| ((i * 89 % 223) as f32 - 111.0) * 0.003)
            .collect();
        let offsets = [0.0f32; EXPERTS];
        let input = Buffer::new(size_of_val(rows.as_slice()))?;
        let weights = Buffer::new(size_of_val(matrix.as_slice()))?;
        let bias = Buffer::new(size_of_val(&offsets))?;
        let logits = Buffer::new(tokens * EXPERTS * size_of::<f32>())?;
        let choices = Buffer::new(tokens * TOP * size_of::<RouterChoice>())?;
        for (buffer, host) in [
            (&input, rows.as_ptr()),
            (&weights, matrix.as_ptr()),
            (&bias, offsets.as_ptr()),
        ] {
            check("upload router window test data", unsafe {
                ds_gpu_upload(buffer.address, host.cast(), buffer.bytes)
            })?;
        }
        let mut scalar_logits = vec![0.0f32; tokens * EXPERTS];
        let mut scalar_choices = vec![RouterChoice::default(); tokens * TOP];
        for token in 0..tokens {
            let projected = logits.at(token * EXPERTS * size_of::<f32>());
            let selected = choices.at(token * TOP * size_of::<RouterChoice>());
            check("project scalar router test row", unsafe {
                ds_gpu_matvec(
                    0,
                    weights.address,
                    input.at(token * COLUMNS * size_of::<f32>()),
                    projected,
                    EXPERTS as u32,
                    COLUMNS as u32,
                )
            })?;
            check("select scalar router test experts", unsafe {
                ds_gpu_router_topk(
                    projected,
                    bias.address,
                    selected,
                    EXPERTS as u32,
                    TOP as u32,
                )
            })?;
        }
        let download = |scores: &mut [f32], selected: &mut [RouterChoice]| {
            check("download router test logits", unsafe {
                ds_gpu_download(scores.as_mut_ptr().cast(), logits.address, logits.bytes)
            })?;
            check("download router test choices", unsafe {
                ds_gpu_download(selected.as_mut_ptr().cast(), choices.address, choices.bytes)
            })
        };
        download(&mut scalar_logits, &mut scalar_choices)?;
        check("project router test window", unsafe {
            ds_gpu_f32_matvec_batch(
                weights.address,
                input.address,
                logits.address,
                COLUMNS as u32,
                EXPERTS as u32,
                tokens as u32,
            )
        })?;
        check("select router test window experts", unsafe {
            ds_gpu_router_topk_batch(
                logits.address,
                bias.address,
                choices.address,
                EXPERTS as u32,
                TOP as u32,
                tokens as u32,
            )
        })?;
        let mut batch_logits = vec![0.0f32; tokens * EXPERTS];
        let mut batch_choices = vec![RouterChoice::default(); tokens * TOP];
        download(&mut batch_logits, &mut batch_choices)?;
        assert_eq!(
            scalar_logits
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>(),
            batch_logits.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );
        assert!(
            scalar_choices
                .iter()
                .zip(batch_choices)
                .all(|(x, y)| x.id == y.id)
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires the configured GPU"]
    fn gpu_router_compares_across_waves_and_checks_the_seventh_score() -> io::Result<()> {
        check_router_cutoff::<512>()?;
        check_router_cutoff::<384>()
    }

    fn check_router_cutoff<const N: usize>() -> io::Result<()> {
        let ids = [N as u32 - 1, 0, 32, 255, 31, 302];
        let scores = [49.0f32, 36.0, 25.0, 16.0, 9.0, 4.0];
        let mut rows = [[0.0f32; N]; 5];
        for row in &mut rows {
            for (id, value) in ids.into_iter().zip(scores) {
                row[id as usize] = value;
            }
        }
        rows[1][300] = scores[5];
        rows[2][128] = f32::NAN;
        // Ties within one lane and across lanes must both fall back,
        // including close but distinct scores at the cutoff.
        rows[3][302 - 32] = scores[5];
        rows[4][200] = scores[5] - 1e-6;
        let offsets = [0.0f32; N];
        let mut results = [[RouterChoice::default(); 6]; 5];
        let logits = Buffer::new(size_of_val(&rows))?;
        let bias = Buffer::new(size_of_val(&offsets))?;
        let choices = Buffer::new(size_of_val(&results))?;
        check("upload test logits", unsafe {
            ds_gpu_upload(logits.address, rows.as_ptr().cast(), logits.bytes)
        })?;
        check("upload test bias", unsafe {
            ds_gpu_upload(bias.address, offsets.as_ptr().cast(), bias.bytes)
        })?;
        check("select test experts", unsafe {
            ds_gpu_router_topk_batch(
                logits.address,
                bias.address,
                choices.address,
                N as u32,
                6,
                5,
            )
        })?;
        check("download test choices", unsafe {
            ds_gpu_download(results.as_mut_ptr().cast(), choices.address, choices.bytes)
        })?;
        assert_eq!(results[0].map(|c| c.id), ids);
        assert_eq!(results[0].map(|c| c.logit), scores);
        assert!(results[1..].iter().all(|row| row[0].id == u32::MAX));
        Ok(())
    }

    #[test]
    #[ignore = "requires the configured GPU"]
    fn gpu_router_selects_ranked_experts_and_defers_ambiguous_results() -> io::Result<()> {
        let logits = Buffer::new(8 * size_of::<f32>())?;
        let bias = Buffer::new(logits.bytes)?;
        let choices = Buffer::new(2 * size_of::<RouterChoice>())?;
        let mut results = [RouterChoice::default(); 2];
        let run = |values: [f32; 8], offsets: [f32; 8], result: &mut [RouterChoice; 2]| {
            check("upload test logits", unsafe {
                ds_gpu_upload(logits.address, values.as_ptr().cast(), logits.bytes)
            })?;
            check("upload test bias", unsafe {
                ds_gpu_upload(bias.address, offsets.as_ptr().cast(), bias.bytes)
            })?;
            check("compute test routing", unsafe {
                ds_gpu_router_topk(logits.address, bias.address, choices.address, 8, 2)
            })?;
            check("download test routing", unsafe {
                ds_gpu_download(result.as_mut_ptr().cast(), choices.address, choices.bytes)
            })
        };
        let mut values = [0.0, 9.0, -16.0, 4.0, 0.5, 2.0, 0.0, 0.0];
        let mut offsets = [0.0; 8];
        offsets[3] = 2.0;
        run(values, offsets, &mut results)?;
        assert_eq!(results.map(|choice| choice.id), [3, 1]);
        assert_eq!(results.map(|choice| choice.logit), [4.0, 9.0]);

        values[4] = values[5];
        run(values, offsets, &mut results)?;
        assert_ne!(results[0].id, u32::MAX);
        values[4] = 9.0;
        run(values, offsets, &mut results)?;
        assert_eq!(results[0].id, u32::MAX);

        values[4] = f32::NAN;
        run(values, offsets, &mut results)?;
        assert_eq!(results[0].id, u32::MAX);
        Ok(())
    }
}
