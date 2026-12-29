//! Single-sequence text inference for the DeepSeek V4.1 Flash GGUF layout.
use std::collections::BTreeMap;
use std::io;
use std::path::Path;
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};
use std::time::Instant;

use serde::Serialize;

use crate::gguf::{Gguf, TensorType, Value};
use crate::packed_gpu::{
    ActivationRow, AttentionGeometry, AttentionLayer, AttentionStep, Expert, PackedMatvec,
    RoutedCacheProfile, RouterChoice, RouterResult, Wave32Matvec, WeightCacheBudget,
};
use crate::profile::{GpuProfile, elapsed_ns};

mod abl;
mod attention;
pub(super) mod cli;
pub mod dspark;
#[cfg(feature = "hip")]
mod engram_batch;
mod engram_prefetch;
mod expert_io;
mod indexer;
mod prefill;
mod prefix;
mod residual;
mod routing_profile;
mod routing_stats;
mod sparse;
mod vision;
use abl::{Abl1, Output};
use attention::AttentionHeads;

const LAYERS: usize = 40;
const DIM: usize = 5120;
const WIDTH: usize = 2304;
const EXPERTS: usize = 384;
const TOP_EXPERTS: usize = 6;
const ROUTE_SCALE: f32 = 1.5;
const STREAMS: usize = 4;
const MIX_SIZE: usize = STREAMS * (2 + STREAMS);
const NORM_EPS: f32 = 1e-20;
const MIX_EPS: f32 = 1e-6;
const HEADS: usize = 64;
const HEAD_DIM: usize = 512;
const ROTARY: usize = 64;
const QUERY_RANK: usize = 1280;
const GROUPS: usize = 8;
const OUT_RANK: usize = 1024;
const PARALLEL_ATTENTION_MIN_ROWS: usize = 24;
const VOCAB: usize = 129280;
const ENGRAM_WIDTH: usize = 256;
const NGRAM: usize = 4;
const ENGRAM_HEADS: usize = 8;
const ENGRAM_ROWS: usize = (NGRAM - 1) * ENGRAM_HEADS;
const ENGRAM_PROJECTION_SLOTS: usize = 256;

const SLIDING_WINDOW: usize = 128;
/// Default context capacity for the public constructors and CLI.
pub const CONTEXT: usize = SLIDING_WINDOW;
pub const MAX_CONTEXT: usize = 262_144;
const MAX_WEIGHT_READ_THREADS: usize = 32;

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

fn sigmoid(value: f32) -> f32 {
    1.0 / (1.0 + (-value).exp())
}

fn router_score(value: f32) -> f32 {
    (value.max(0.0) + (-value.abs()).exp().ln_1p()).sqrt()
}

fn ranked_router_choices<const EXPERTS: usize, const TOP: usize>(
    logits: &[f32; EXPERTS],
    bias: &[f32],
) -> [RouterChoice; TOP] {
    let scores = std::array::from_fn::<_, EXPERTS, _>(|id| router_score(logits[id]) + bias[id]);
    let mut ids = std::array::from_fn::<_, EXPERTS, _>(|id| id);
    let by_rank = |&a: &usize, &b: &usize| scores[b].total_cmp(&scores[a]).then_with(|| a.cmp(&b));
    let (selected, _, _) = ids.select_nth_unstable_by(TOP, by_rank);
    selected.sort_unstable_by(by_rank);
    std::array::from_fn(|rank| RouterChoice {
        id: selected[rank] as u32,
        logit: logits[selected[rank]],
    })
}

fn inverse_rms(values: &[f32]) -> f32 {
    inverse_rms_from_sum(values.iter().map(|value| value * value).sum(), values.len())
}

fn inverse_rms_from_sum(sum: f32, len: usize) -> f32 {
    (sum / len as f32 + NORM_EPS).sqrt().recip()
}

fn apply_rms(weights: &[f32], data: &mut [f32]) {
    let scale = inverse_rms(data);
    for (value, weight) in data.iter_mut().zip(weights) {
        *value *= weight * scale;
    }
}

struct LayerExperts {
    layer: usize,
    shared: [String; 3],
    routed: [String; 3],
}

impl LayerExperts {
    fn new(layer: usize) -> Self {
        let names = |suffix| {
            ["gate", "up", "down"].map(|role| block(layer, &format!("ffn_{role}_{suffix}.weight")))
        };
        Self {
            layer,
            shared: names("shexp"),
            routed: names("exps"),
        }
    }

    fn expert(&self, id: Option<usize>, scale: f32) -> Expert<'_> {
        let names = if id.is_some() {
            &self.routed
        } else {
            &self.shared
        };
        let rows = [WIDTH, WIDTH, DIM].map(|width| (id.unwrap_or(0) * width) as u64);
        Expert {
            sources: std::array::from_fn(|i| (names[i].as_str(), rows[i])),
            routed: id.map(|id| (self.layer, id)),
            scale,
        }
    }
}

fn expert_tensor_names() -> Vec<[String; 3]> {
    (0..LAYERS)
        .map(|layer| {
            ["gate", "up", "down"].map(|role| block(layer, &format!("ffn_{role}_exps.weight")))
        })
        .collect()
}

fn block(layer: usize, name: &str) -> String {
    format!("blk.{layer}.{name}")
}

fn layer_tensor(name: &str) -> Option<(usize, &str)> {
    let (layer, role) = name.strip_prefix("blk.")?.split_once('.')?;
    let layer = layer.parse::<usize>().ok()?;
    (layer < LAYERS).then_some((layer, role))
}

fn resident_tensor(name: &str) -> bool {
    if matches!(name, "output.weight" | "output_norm.weight") {
        return true;
    }
    let Some((_, name)) = layer_tensor(name) else {
        return false;
    };
    name.starts_with("hc_")
        || (name.starts_with("attn_") && !name.contains("indexer"))
        || matches!(name, "engram_kv.weight" | "exp_probs_b.bias")
        || (name.starts_with("ffn_") && !name.ends_with("_exps.weight"))
}

fn packed_weight_capacity(model: &Gguf, head_rows: usize) -> io::Result<usize> {
    let head_bytes = model
        .tensor("output.weight")?
        .row_bytes
        .checked_mul(head_rows as u64)
        .ok_or_else(|| invalid("output head size overflow"))?;
    let max_projection_rows = (HEADS * HEAD_DIM).max((STREAMS + 1) * DIM) as u64;
    let mut capacity = head_bytes;
    for (name, tensor) in &model.tensors {
        let rows = match name.as_str() {
            "output.weight" => continue,
            "token_embd.weight" | "per_layer_token_embd.weight" => 1,
            // Only one matrix is uploaded per call, even for tensors with an expert or group axis.
            _ => tensor
                .dimensions
                .get(1)
                .copied()
                .unwrap_or(1)
                .min(max_projection_rows),
        };
        let bytes = tensor
            .row_bytes
            .checked_mul(rows)
            .ok_or_else(|| invalid("packed matrix size overflow"))?;
        capacity = capacity.max(bytes);
    }
    usize::try_from(capacity).map_err(io::Error::other)
}

fn expert_weight_capacity(model: &Gguf) -> io::Result<usize> {
    let bytes = model
        .tensors
        .iter()
        .filter_map(|(name, tensor)| {
            let (_, role) = layer_tensor(name)?;
            let rows = match role {
                "ffn_gate_exps.weight"
                | "ffn_gate_shexp.weight"
                | "ffn_up_exps.weight"
                | "ffn_up_shexp.weight" => WIDTH,
                "ffn_down_exps.weight" | "ffn_down_shexp.weight" => DIM,
                _ => return None,
            };
            Some(
                tensor
                    .row_bytes
                    .checked_mul(rows as u64)
                    .ok_or_else(|| invalid("expert matrix size overflow")),
            )
        })
        .try_fold(0, |largest, bytes| Ok::<_, io::Error>(largest.max(bytes?)))?;
    usize::try_from(bytes).map_err(io::Error::other)
}

fn meta_array(model: &Gguf, key: &str) -> io::Result<Vec<u64>> {
    let Some(Value::Array(values)) = model.metadata.get(key) else {
        return Err(invalid(format!("missing {key} array")));
    };
    values
        .iter()
        .map(|value| match value {
            // The token map uses -1 for tokens excluded from Engram hashing.
            Value::Signed(-1) => Ok(u64::MAX),
            _ => value
                .as_u64()
                .ok_or_else(|| invalid(format!("invalid {key} value"))),
        })
        .collect()
}

struct EngramProjection {
    rows: [u64; ENGRAM_ROWS],
    round_input: bool,
    values: Vec<f32>,
}

struct Engram {
    hints: Option<engram_prefetch::Hints>,
    layers: Vec<u64>,
    gate_weights: Vec<Vec<f32>>,
    token_map: Vec<u64>,
    multipliers: Vec<u64>,
    moduli: Vec<u64>,
    offsets: Vec<u64>,
    pad: u64,
    projections: Vec<Vec<Option<EngramProjection>>>,
    #[cfg(feature = "hip")]
    batch_values: Vec<f32>,
}

impl Engram {
    fn read(model: &Gguf, gpu: &mut PackedMatvec) -> io::Result<Self> {
        let layers = meta_array(model, "deepseek41.ple.layers")?;
        let token_map = meta_array(model, "deepseek41.engram.token_map")?;
        let multipliers = meta_array(model, "deepseek41.ple.layer_multipliers")?;
        let moduli = meta_array(model, "deepseek41.ple.head_vocab_sizes")?;
        let offsets = meta_array(model, "deepseek41.ple.head_offsets")?;
        if layers != [1, 14]
            || token_map.len() != VOCAB
            || multipliers.len() != layers.len() * NGRAM
            || moduli.len() != layers.len() * ENGRAM_ROWS
            || offsets.len() != moduli.len()
            || moduli.contains(&0)
            || token_map[2] == u64::MAX
        {
            return Err(invalid("unexpected DS V4.1 Flash Engram metadata"));
        }
        let rows = model
            .tensor("per_layer_token_embd.weight")?
            .dimensions
            .as_slice();
        if rows.len() != 2
            || rows[0] != ENGRAM_WIDTH as u64
            || offsets.iter().zip(&moduli).any(|(&offset, &modulus)| {
                offset.checked_add(modulus).is_none_or(|end| end > rows[1])
            })
        {
            return Err(invalid("Engram table disagrees with its metadata"));
        }
        let pad = token_map[2];
        let mut gate_weights = Vec::with_capacity(layers.len());
        for &layer in &layers {
            let name = block(layer as usize, "engram_gate.weight");
            let mut values = vec![0.0; STREAMS * DIM];
            gpu.unpack_rows(model, &name, 0, DIM, &mut values)?;
            gate_weights.push(values);
        }
        Ok(Self {
            layers,
            gate_weights,
            token_map,
            multipliers,
            moduli,
            offsets,
            pad,
            projections: Vec::new(),
            #[cfg(feature = "hip")]
            batch_values: Vec::new(),
            hints: None,
        })
    }

    fn reserve_projections(&mut self) {
        self.projections = (0..self.layers.len())
            .map(|_| (0..ENGRAM_PROJECTION_SLOTS).map(|_| None).collect())
            .collect();
    }

    fn rows(&self, module: usize, history: &[u32]) -> [u64; ENGRAM_ROWS] {
        let mut hashes = [0; ENGRAM_ROWS];
        let mut rolling = 0;
        let mut blocked = false;
        for distance in 0..NGRAM {
            let index = history.len().checked_sub(distance + 1);
            let token = index.map_or(u64::MAX, |i| self.token_map[history[i] as usize]);
            blocked |= token == u64::MAX;
            let token = if blocked { self.pad } else { token };
            rolling ^= token.wrapping_mul(self.multipliers[module * NGRAM + distance]);
            if distance > 0 {
                let first = (distance - 1) * ENGRAM_HEADS;
                for (i, row) in hashes.iter_mut().enumerate().skip(first).take(ENGRAM_HEADS) {
                    let column = module * ENGRAM_ROWS + i;
                    *row = self.offsets[column] + rolling % self.moduli[column];
                }
            }
        }
        hashes
    }
}

#[derive(Clone)]
struct Mix {
    pre: [f32; STREAMS],
    post: [f32; STREAMS],
    residual: [[f32; STREAMS]; STREAMS],
}

impl Mix {
    fn from_scores(scores: &[f32; MIX_SIZE], norm: f32, scale: &[f32], base: &[f32]) -> Self {
        let pre = std::array::from_fn(|i| sigmoid(scores[i] * norm * scale[0] + base[i]) + MIX_EPS);
        let post = std::array::from_fn(|i| {
            let i = i + STREAMS;
            2.0 * sigmoid(scores[i] * norm * scale[1] + base[i])
        });
        let mut residual: [[f32; STREAMS]; STREAMS] = std::array::from_fn(|i| {
            std::array::from_fn(|j| {
                let index = 2 * STREAMS + i * STREAMS + j;
                scores[index] * norm * scale[2] + base[index]
            })
        });
        for row in &mut residual {
            let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            *row = row.map(|value| (value - max).exp());
            let sum = row.iter().sum::<f32>();
            *row = row.map(|value| value / sum + MIX_EPS);
        }
        for round in 0..20 {
            if round > 0 {
                for row in &mut residual {
                    let sum = row.iter().sum::<f32>() + MIX_EPS;
                    *row = row.map(|value| value / sum);
                }
            }
            for column in 0..STREAMS {
                let sum = residual.iter().map(|row| row[column]).sum::<f32>() + MIX_EPS;
                for row in &mut residual {
                    row[column] /= sum;
                }
            }
        }
        Self {
            pre,
            post,
            residual,
        }
    }

    fn collapse(streams: &[f32], weights: &[f32; STREAMS]) -> Vec<f32> {
        let mut output = vec![0.0; DIM];
        Self::collapse_into(streams, weights, &mut output);
        output
    }

    fn collapse_into(streams: &[f32], weights: &[f32; STREAMS], output: &mut [f32]) {
        let output: &mut [f32; DIM] = output.try_into().expect("complete layer input");
        let ([a, b, c, d], []) = streams.as_chunks::<DIM>() else {
            unreachable!("four complete streams")
        };
        let [wa, wb, wc, wd] = *weights;
        for (i, dst) in output.iter_mut().enumerate() {
            // Preserve the initial addition, including the sign of zero.
            let mut x = 0.0 + a[i] * wa;
            x += b[i] * wb;
            x += c[i] * wc;
            x += d[i] * wd;
            *dst = x;
        }
    }

    fn expand(&self, update: &[f32], streams: &mut [f32]) {
        let ([a, b, c, d], []) = streams.as_chunks_mut::<DIM>() else {
            unreachable!("four complete streams")
        };
        let update: &[f32; DIM] = update.try_into().expect("complete layer output");
        // Read all four sources before replacing any element at this position.
        for i in 0..DIM {
            let old = [a[i], b[i], c[i], d[i]];
            let next: [f32; STREAMS] = std::array::from_fn(|dst| {
                let mut x = update[i] * self.post[dst];
                for (value, row) in old.iter().zip(&self.residual) {
                    x += row[dst] * value;
                }
                x
            });
            [a[i], b[i], c[i], d[i]] = next;
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
enum PendingPair {
    Host((Vec<f32>, Vec<f32>)),
    #[cfg(feature = "hip")]
    Device(usize),
}
type CompressionPending = Option<PendingPair>;

#[derive(Default)]
struct AttentionState {
    local: Vec<Vec<f32>>,
    compressed: Vec<Vec<f32>>,
    pending: CompressionPending,
}

#[derive(Default, Serialize)]
pub struct StepProfile {
    embedding_ns: u64,
    engram_ns: u64,
    connections_and_norm_ns: u64,
    attention_ns: u64,
    attention_heads_ns: u64,
    parallel_attention_layers: usize,
    grouped_attention_head_layers: usize,
    router_ns: u64,
    moe_ns: u64,
    skipped_cold_experts: u64,
    output_head_ns: u64,
    output_head_q8_1: u64,
    engram_q8_1: u64,
    engram_projection_cache_hits: u64,
    engram_hint_pages: u64,
    gpu: GpuProfile,
}

/// Select the expert arithmetic and how many routed experts to evaluate.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum ExpertMode {
    Fp32,
    #[default]
    Q8,
    Q8SkipWeakest,
}

// A nearly resident model has little to gain from approximate routing.
fn effective_tail_skip(share: f32, slots: usize) -> f32 {
    if slots == 0 || slots * 10 >= LAYERS * EXPERTS * 9 {
        0.0
    } else {
        share
    }
}

impl ExpertMode {
    fn name(self) -> &'static str {
        match self {
            Self::Fp32 => "fp32",
            Self::Q8 => "q8",
            Self::Q8SkipWeakest => "q8-skip-weakest",
        }
    }
}

pub struct DeepSeek41<'a> {
    model: &'a Gguf,
    gpu: PackedMatvec,
    vectors: BTreeMap<String, Vec<f32>>,
    ablation: Option<Abl1>,
    engram: Engram,
    ratios: Vec<u64>,
    sources: Vec<usize>,
    attention: Vec<AttentionState>,
    index: Option<indexer::Index>,
    images: BTreeMap<usize, Vec<f32>>,
    parallel_attention: bool,
    grouped_attention_heads: bool,
    grouped_attention_output: bool,
    paired_attention_input: bool,
    q8_output_head: bool,
    q8_engram: bool,
    expert_mode: ExpertMode,
    max_cold_share: f32,
    dspark_cold_experts: Option<routing_profile::VerificationFilter>,
    fast_verify: bool,
    auto_verify: bool,
    lookahead: Option<prefill::Lookahead>,
    adaptive_verification: bool,
    skip_lone_ssd: bool,
    sparse_prefill: bool,
    prompt_skip: bool,
    rebuild_upper_cache: bool,
    verify_times: [prefill::VerifyTimes; 10],
    batch_verifications: usize,
    upper_rows_skipped: usize,
    prefill_experts: usize,
    decode_experts: usize,
    ssd_tail_keep: usize,
    host_tail_keep: usize,
    ssd_skip_coverage_pct: u32,
    tail_skip_w: f32,
    disk_tail: Option<prefill::DiskTail>,
    resident_experts_only: bool,
    expert_io: Option<expert_io::ExpertIo>,
    skipped_disk_routes: u64,
    context: usize,
    gpu_residual_prefill: bool,
    history: Vec<u32>,
    cancelled: Arc<AtomicBool>,
    profile: Option<StepProfile>,
    routing_stats: Option<routing_stats::Stats>,
    routing_counts: Option<Vec<Vec<u32>>>,
    dspark_capture: Option<dspark::TargetCapture>,
    dspark_output_window: usize,
    verification_output_pairs: usize,
}

impl<'a> DeepSeek41<'a> {
    pub fn new(model: &'a Gguf) -> io::Result<Self> {
        Self::new_with_expert_mode(model, ExpertMode::default())
    }

    pub fn new_with_expert_mode(model: &'a Gguf, mode: ExpertMode) -> io::Result<Self> {
        Self::with_cache_budget(
            model,
            WeightCacheBudget::default(),
            RoutedCacheProfile::default(),
            mode,
            true,
            CONTEXT,
            false,
        )?
        .with_q8_dense_projections(true, true)
    }

    fn preload_host_experts(
        &mut self,
        counts: &[Vec<u32>],
        budget: usize,
        headroom: Option<usize>,
        file_pages: bool,
    ) -> io::Result<()> {
        let names = expert_tensor_names();
        let names = names
            .iter()
            .map(|names| names.each_ref().map(String::as_str))
            .collect::<Vec<_>>();
        self.gpu
            .load_host_experts(self.model, &names, counts, budget, headroom, file_pages)
    }

    fn with_cache_budget(
        model: &'a Gguf,
        budget: WeightCacheBudget,
        profile: RoutedCacheProfile<'_>,
        expert_mode: ExpertMode,
        bf16_residual_mix: bool,
        context: usize,
        fp16_index: bool,
    ) -> io::Result<Self> {
        if !(CONTEXT..=MAX_CONTEXT).contains(&context) {
            return Err(invalid("unsupported DeepSeek context length"));
        }
        let expected = [
            ("deepseek41.block_count", LAYERS),
            ("deepseek41.embedding_length", DIM),
            ("deepseek41.expert_feed_forward_length", WIDTH),
            ("deepseek41.expert_count", EXPERTS),
            ("deepseek41.expert_used_count", TOP_EXPERTS),
            ("deepseek41.expert_shared_count", 1),
            ("deepseek41.attention.head_count", HEADS),
            ("deepseek41.attention.key_length", HEAD_DIM),
            ("deepseek41.attention.q_lora_rank", QUERY_RANK),
            ("deepseek41.attention.output_group_count", GROUPS),
            ("deepseek41.attention.output_lora_rank", OUT_RANK),
            ("deepseek41.attention.sliding_window", SLIDING_WINDOW),
            ("deepseek41.attention.indexer.top_k", 512),
            ("deepseek41.rope.dimension_count", ROTARY),
            ("deepseek41.hyper_connection.count", STREAMS),
            ("deepseek41.hyper_connection.sinkhorn_iterations", 20),
            ("deepseek41.ple.ngram_size", NGRAM),
            ("deepseek41.ple.heads_per_ngram", ENGRAM_HEADS),
        ];
        if model
            .metadata
            .get("general.architecture")
            .and_then(Value::as_str)
            != Some("deepseek41")
        {
            return Err(invalid("expected a DeepSeek V4.1 GGUF"));
        }
        for (key, value) in expected {
            if model.metadata.get(key).and_then(Value::as_u64) != Some(value as u64) {
                return Err(invalid(format!("unsupported DS V4.1 Flash setting {key}")));
            }
        }
        let mut ratios = meta_array(model, "deepseek41.attention.compress_ratios")?;
        // The checkpoint metadata also includes the draft layers after the target model.
        ratios.truncate(LAYERS);
        let source_layers = meta_array(model, "deepseek41.attention.kv_source_layers")?;
        if ratios.len() != LAYERS
            || ratios.iter().any(|&ratio| ratio > 2)
            || source_layers != [2, 8, 14, 20]
        {
            return Err(invalid("unexpected DS V4.1 Flash compression schedule"));
        }
        let mut sources = Vec::with_capacity(LAYERS);
        let mut source = 0;
        for (layer, &ratio) in ratios.iter().enumerate() {
            if source_layers.contains(&(layer as u64)) {
                source = layer;
            }
            if ratio != 0 && ratios[source] != ratio {
                return Err(invalid("compressed KV source has a different ratio"));
            }
            sources.push(source);
        }

        let mut names = model
            .tensors
            .keys()
            .map(String::as_str)
            .filter(|name| resident_tensor(name) || (context > 512 && name.contains(".indexer.")))
            .collect::<Vec<_>>();
        let mut vectors = BTreeMap::new();
        let input_capacity = (STREAMS * DIM).max(HEADS * HEAD_DIM);
        let mut gpu =
            PackedMatvec::new(packed_weight_capacity(model, VOCAB)?, input_capacity, VOCAB)?;
        let engram = Engram::read(model, &mut gpu)?;
        let index = indexer::Index::reserve(model, context, &ratios, fp16_index)?;
        if budget.limit != Some(0) {
            gpu =
                gpu.with_expert_scratch(WIDTH, expert_weight_capacity(model)?, TOP_EXPERTS + 1)?;
            for &name in &names {
                let tensor = &model.tensors[name];
                if let [columns] = tensor.dimensions.as_slice()
                    && *columns <= (STREAMS * DIM) as u64
                {
                    let mut values = vec![0.0; *columns as usize];
                    gpu.unpack_row(model, name, 0, &mut values)?;
                    vectors.insert(name.to_owned(), values);
                }
            }
            names.retain(|&name| !vectors.contains_key(name));
        }
        // Under a small cap, prioritize the matrices that save the largest transfers.
        names.sort_by_key(|&name| std::cmp::Reverse(model.tensors[name].bytes));
        let routed = expert_tensor_names();
        let routed = routed
            .iter()
            .map(|names| names.each_ref().map(String::as_str))
            .collect::<Vec<_>>();
        if expert_mode != ExpertMode::Fp32 {
            gpu.reserve_expert_q8(DIM)?;
        }
        let gpu =
            gpu.with_weight_cache_rounding(model, names, &routed, profile, budget, |name| {
                bf16_residual_mix
                    && layer_tensor(name).is_some_and(|(_, role)| {
                        matches!(role, "hc_attn_fn.weight" | "hc_ffn_fn.weight")
                    })
            })?;
        let tail_skip_w = if expert_mode == ExpertMode::Q8 {
            super::config::DEFAULT_TAIL_SKIP_W as f32
        } else {
            0.0
        };
        let gpu_slots = gpu.routed_cache_slots();
        let engine = Self {
            model,
            gpu,
            vectors,
            ablation: None,
            engram,
            ratios,
            sources,
            index,
            images: BTreeMap::new(),
            attention: (0..LAYERS).map(|_| AttentionState::default()).collect(),
            parallel_attention: false,
            grouped_attention_heads: true,
            grouped_attention_output: true,
            paired_attention_input: true,
            q8_output_head: false,
            q8_engram: false,
            expert_mode,
            max_cold_share: 0.0,
            dspark_cold_experts: None,
            fast_verify: false,
            auto_verify: false,
            lookahead: None,
            adaptive_verification: false,
            skip_lone_ssd: false,
            sparse_prefill: false,
            prompt_skip: false,
            rebuild_upper_cache: false,
            verify_times: Default::default(),
            batch_verifications: 0,
            upper_rows_skipped: 0,
            prefill_experts: TOP_EXPERTS,
            decode_experts: TOP_EXPERTS,
            ssd_tail_keep: 0,
            host_tail_keep: 0,
            ssd_skip_coverage_pct: 0,
            tail_skip_w: effective_tail_skip(tail_skip_w, gpu_slots),
            disk_tail: None,
            resident_experts_only: false,
            expert_io: None,
            skipped_disk_routes: 0,
            context,
            gpu_residual_prefill: false,
            history: Vec::with_capacity(context),
            cancelled: Arc::default(),
            profile: None,
            routing_stats: None,
            routing_counts: None,
            dspark_capture: None,
            dspark_output_window: 0,
            verification_output_pairs: 0,
        };
        if budget.limit != Some(0) && PackedMatvec::supports_wave32_matvec() {
            engine
                .with_wave32_matvec()
                .map(Self::with_fused_expert_gate_up)
        } else {
            Ok(engine)
        }
    }

    pub fn enable_profile(&mut self) -> io::Result<()> {
        self.gpu.enable_profile()?;
        self.profile = Some(StepProfile::default());
        Ok(())
    }

    pub fn take_profile(&mut self) -> Option<StepProfile> {
        self.profile.as_mut().map(|profile| {
            let mut step = std::mem::take(profile);
            step.gpu = self.gpu.take_profile();
            step
        })
    }

    fn measure<T>(
        &mut self,
        counter: impl FnOnce(&mut StepProfile) -> &mut u64,
        run: impl FnOnce(&mut Self) -> T,
    ) -> T {
        let started = self.profile.is_some().then(Instant::now);
        let result = run(self);
        if let (Some(profile), Some(started)) = (&mut self.profile, started) {
            *counter(profile) += elapsed_ns(started);
        }
        result
    }

    pub fn with_abl1(mut self, path: &Path) -> io::Result<Self> {
        if !self.history.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "select ABL1 before processing the first token",
            ));
        }
        let edit = Abl1::open(path, DIM, LAYERS)?;
        if self.gpu.residual_rows() != 0 {
            let (basis, rank) = edit.directions();
            self.gpu.reserve_residual_directions(basis, rank)?;
        }
        self.ablation = Some(edit);
        Ok(self)
    }

    /// Skip disk-only routes below this fraction during single-token execution
    /// and verification. Zero disables the approximation. Kept weights are unchanged.
    pub fn with_tail_skip_w(mut self, share: f32) -> io::Result<Self> {
        if !(0.0..=0.15).contains(&share)
            || !self.history.is_empty()
            || (share > 0.0 && (self.expert_mode != ExpertMode::Q8 || self.max_cold_share > 0.0))
        {
            return Err(invalid(
                "select a disk tail share from 0 to 0.15 with Q8 before generation",
            ));
        }
        self.tail_skip_w = effective_tail_skip(share, self.gpu.routed_cache_slots());
        Ok(self)
    }

    /// Allow omitting at most one uncached, single-use expert per token and layer.
    /// A zero share preserves the full router result.
    pub fn with_max_cold_share(mut self, share: f32) -> io::Result<Self> {
        if !(0.0..=0.15).contains(&share)
            || self.disk_tail.is_some()
            || self.expert_mode != ExpertMode::Q8
            || !self.history.is_empty()
            || self.gpu.routed_cache_bytes() == 0
        {
            return Err(invalid(
                "select a cold expert share from 0 to 0.15 with Q8 and a routed cache before generation",
            ));
        }
        self.tail_skip_w = 0.0;
        self.max_cold_share = share;
        Ok(self)
    }

    pub fn with_gpu_router(mut self) -> io::Result<Self> {
        if !self.history.is_empty() {
            return Err(invalid(
                "select the router before processing the first token",
            ));
        }
        if !self.vectors.is_empty() {
            let mut bias = Vec::with_capacity(LAYERS * EXPERTS);
            for layer in 0..LAYERS {
                bias.extend(self.vector(&block(layer, "exp_probs_b.bias"), EXPERTS)?);
            }
            self.gpu.reserve_router(&bias, TOP_EXPERTS)?;
            // Host prefill can span more rows than GPU residual verification.
            #[cfg(feature = "cuda")]
            self.gpu.reserve_router_window(CONTEXT)?;
        }
        Ok(self)
    }

    pub fn with_wave32_matvec(mut self) -> io::Result<Self> {
        use TensorType::{Iq1M, Iq1S, Iq2S, Iq2Xs, Iq2Xxs, Iq3Xxs, Q2K, Q5K, Q6K, Q8_0};
        self.gpu.enable_wave32_matvec(&[
            Wave32Matvec {
                shape: (WIDTH as u32, DIM as u32),
                kinds: &[Iq1M, Iq1S, Iq2S, Iq2Xs, Iq2Xxs, Iq3Xxs, Q2K, Q5K, Q6K, Q8_0],
            },
            Wave32Matvec {
                shape: (DIM as u32, VOCAB as u32),
                kinds: &[Q6K],
            },
            Wave32Matvec {
                shape: (QUERY_RANK as u32, (HEADS * HEAD_DIM) as u32),
                kinds: &[Q6K, Q8_0],
            },
            Wave32Matvec {
                shape: (((HEADS / GROUPS) * HEAD_DIM) as u32, OUT_RANK as u32),
                kinds: &[Q6K],
            },
            Wave32Matvec {
                shape: ((GROUPS * OUT_RANK) as u32, DIM as u32),
                kinds: &[Q6K],
            },
        ])?;
        Ok(self)
    }

    pub fn with_shared_matvec(mut self) -> Self {
        self.gpu.use_shared_matvec();
        self
    }

    pub fn with_expert_read_ahead(mut self) -> io::Result<Self> {
        self.gpu.enable_expert_read_ahead(self.model)?;
        Ok(self)
    }

    /// Use io_uring for routed expert misses. Optional mirror shards must stay
    /// immutable and byte-identical to the originals throughout inference.
    /// Startup checks file sizes and samples up to 10 MiB per shard.
    #[cfg(feature = "hip")]
    pub fn with_io_uring(mut self, mirror: Option<&Path>) -> io::Result<Self> {
        self.gpu.enable_io_uring(self.model, mirror)?;
        Ok(self)
    }

    pub fn with_parallel_weight_reads(self) -> io::Result<Self> {
        self.with_weight_read_threads(3)
    }

    /// Choose the number of workers used for large reads. One uses serial reads.
    pub fn with_weight_read_threads(mut self, threads: usize) -> io::Result<Self> {
        if !(1..=MAX_WEIGHT_READ_THREADS).contains(&threads) || !self.history.is_empty() {
            return Err(invalid(
                "select 1..=32 weight read threads before processing tokens",
            ));
        }
        self.gpu.set_weight_read_threads(threads)?;
        Ok(self)
    }

    pub fn with_parallel_attention(mut self) -> io::Result<Self> {
        self.gpu.reserve_cpu_workers()?;
        self.parallel_attention = true;
        Ok(self)
    }

    pub fn without_grouped_attention_heads(mut self) -> Self {
        self.grouped_attention_heads = false;
        self
    }

    pub fn with_resident_experts_first(mut self) -> io::Result<Self> {
        self.gpu.enable_resident_experts_first(DIM)?;
        Ok(self)
    }

    pub fn with_resident_expert_batch(mut self) -> io::Result<Self> {
        self.gpu.enable_resident_expert_batch(DIM)?;
        Ok(self)
    }

    pub fn with_fused_expert_gate_up(mut self) -> Self {
        self.gpu.set_fused_expert_gate_up(true);
        self
    }

    pub fn without_fused_expert_gate_up(mut self) -> Self {
        self.gpu.set_fused_expert_gate_up(false);
        self
    }

    pub fn without_grouped_attention_output(mut self) -> Self {
        self.grouped_attention_output = false;
        self
    }

    pub fn without_paired_attention_input(mut self) -> Self {
        self.paired_attention_input = false;
        self
    }

    pub fn without_fused_attention_input(mut self) -> Self {
        self.gpu.set_fused_paired_projections(false);
        self
    }

    pub fn with_chained_attention_input(mut self) -> io::Result<Self> {
        if self.paired_attention_input
            && self.gpu.resident_weight_bytes() > 0
            && self.gpu.query_norm_bytes() == 0
        {
            let mut norms = Vec::with_capacity(LAYERS * QUERY_RANK);
            for layer in 0..LAYERS {
                norms.extend(self.vector(&block(layer, "attn_q_a_norm.weight"), QUERY_RANK)?);
            }
            self.gpu.reserve_query_norms(&norms, QUERY_RANK)?;
        }
        Ok(self)
    }

    /// Keep the attention sequence on the GPU when every layer can use it.
    pub fn with_gpu_attention(self) -> io::Result<Self> {
        self.with_attention_cache_precision(false)
    }

    pub fn with_fp16_kv(self) -> io::Result<Self> {
        let engine = self.with_attention_cache_precision(true)?;
        if !engine.gpu.has_fp16_kv() {
            return Err(invalid("FP16 KV requires resident GPU attention"));
        }
        Ok(engine)
    }

    fn with_attention_cache_precision(mut self, half_kv: bool) -> io::Result<Self> {
        if !self.history.is_empty() {
            return Err(io::Error::other(
                "reserve GPU attention before processing tokens",
            ));
        }
        if !self.grouped_attention_output
            || !self.paired_attention_input
            || self.gpu.resident_weight_bytes() == 0
            || self.gpu.attention_cache_bytes() != 0
        {
            return Ok(self);
        }
        self = self.with_chained_attention_input()?;
        let sources = (0..LAYERS)
            .filter(|&layer| self.ratios[layer] != 0 && self.sources[layer] == layer)
            .collect::<Vec<_>>();
        let mut layers = Vec::with_capacity(LAYERS);
        for layer in 0..LAYERS {
            let name = |key| block(layer, &format!("attn_{key}.weight"));
            layers.push(AttentionLayer {
                query: ["q_a", "q_b", "kv"].map(name),
                projection: ["output_a", "output_b"].map(name),
                kv_norm: self.vector(&name("kv_a_norm"), HEAD_DIM)?,
                sink: self.vector(&name("sinks"), HEADS)?,
                compressed_source: (self.ratios[layer] != 0)
                    .then(|| {
                        sources
                            .iter()
                            .position(|&source| source == self.sources[layer])
                    })
                    .flatten(),
            });
        }
        // Small dense banks share the local transposed key stride.
        let capacities: Vec<_> = sources
            .iter()
            .map(|&layer| {
                if self.index.is_some() {
                    self.context / self.ratios[layer] as usize
                } else {
                    self.context
                }
            })
            .collect();
        self.gpu.reserve_attention(
            self.model,
            AttentionGeometry {
                input: DIM,
                heads: HEADS,
                width: HEAD_DIM,
                rows: self.context,
                local_window: SLIDING_WINDOW,
                grouped_output: (GROUPS, OUT_RANK),
                half_kv,
            },
            &layers,
            &capacities,
        )?;
        Ok(self)
    }

    pub fn with_q8_attention_output(mut self) -> io::Result<Self> {
        if !self.history.is_empty() {
            return Err(invalid(
                "reserve Q8_1 attention output before processing tokens",
            ));
        }
        if !self.grouped_attention_output || self.gpu.resident_weight_bytes() == 0 {
            return Err(invalid(
                "Q8_1 attention output requires grouped projections with resident weights",
            ));
        }
        self.gpu.reserve_attention_output_q8(HEADS * HEAD_DIM)?;
        Ok(self)
    }

    pub fn with_q8_dense_projections(mut self, head: bool, engram: bool) -> io::Result<Self> {
        if !self.history.is_empty() {
            return Err(invalid("reserve Q8_1 projections before processing tokens"));
        }
        let supported = |name: &str| {
            self.model
                .tensors
                .get(name)
                .is_some_and(|tensor| PackedMatvec::supports_dense_q8(tensor.kind))
        };
        self.q8_output_head = head && supported("output.weight");
        self.q8_engram = engram
            && self
                .engram
                .layers
                .iter()
                .any(|&layer| supported(&block(layer as usize, "engram_kv.weight")));
        if self.q8_output_head || self.q8_engram {
            self.gpu
                .reserve_dense_q8_input((ENGRAM_ROWS * ENGRAM_WIDTH).max(DIM))?;
        }
        Ok(self)
    }

    pub fn with_q8_attention_input(self) -> io::Result<Self> {
        let mut engine = self.with_gpu_attention()?;
        if engine.gpu.attention_cache_bytes() == 0 {
            return Err(invalid(
                "Q8_1 attention input requires resident GPU attention",
            ));
        }
        engine.gpu.reserve_query_q8_input(DIM)?;
        Ok(engine)
    }

    /// Reuse resident attention weights across adjacent positions.
    pub fn with_paired_gpu_attention(mut self) -> io::Result<Self> {
        if !self.history.is_empty() {
            return Err(io::Error::other(
                "reserve paired GPU attention before processing tokens",
            ));
        }
        #[cfg(feature = "cuda")]
        self.gpu.reserve_attention_window(
            self.prefill_capacity().clamp(2, residual::ORDERED_ROWS),
            false,
        )?;
        #[cfg(feature = "hip")]
        self.gpu.reserve_attention_pair()?;
        Ok(self)
    }

    fn matrix(
        &mut self,
        name: &str,
        row: usize,
        input: &[f32],
        length: usize,
    ) -> io::Result<Vec<f32>> {
        let mut result = vec![0.0; length];
        self.gpu
            .rows(self.model, name, row as u64, input, &mut result)?;
        Ok(result)
    }

    fn unpack(&mut self, name: &str, row: u64, length: usize) -> io::Result<Vec<f32>> {
        let mut result = vec![0.0; length];
        self.gpu.unpack_row(self.model, name, row, &mut result)?;
        Ok(result)
    }

    fn vector(&mut self, name: &str, length: usize) -> io::Result<Vec<f32>> {
        if let Some(values) = self
            .vectors
            .get(name)
            .filter(|values| values.len() == length)
        {
            return Ok(values.clone());
        }
        self.unpack(name, 0, length)
    }

    fn norm(&mut self, name: &str, data: &mut [f32]) -> io::Result<()> {
        let weights = self.vector(name, data.len())?;
        apply_rms(&weights, data);
        Ok(())
    }

    fn mix_input(
        &mut self,
        layer: usize,
        sublayer: &str,
        stream: &[f32],
        previous_weights: &[f32; STREAMS],
    ) -> io::Result<(Mix, Vec<f32>)> {
        let label = |key| block(layer, &format!("hc_{sublayer}_{key}.weight"));
        let norm_tensor = block(layer, &format!("{sublayer}_norm.weight"));
        let weights = self.vector(&norm_tensor, DIM)?;
        let mut scores = [0.0; MIX_SIZE];
        let (norm, input) =
            self.gpu
                .rows_while(self.model, &label("fn"), 0, stream, &mut scores, || {
                    // The sublayer input uses the preceding mix's coefficients.
                    let norm = inverse_rms(stream);
                    let mut input = Mix::collapse(stream, previous_weights);
                    apply_rms(&weights, &mut input);
                    (norm, input)
                })?;
        let base = self.vector(&label("base"), MIX_SIZE)?;
        let scale = self.vector(&label("scale"), 3)?;
        Ok((Mix::from_scores(&scores, norm, &scale, &base), input))
    }

    fn apply_engram(
        &mut self,
        layer: usize,
        module: usize,
        position: usize,
        streams: &mut [f32],
    ) -> io::Result<()> {
        let rows = self.engram.rows(module, &self.history[..=position]);
        let mut uncached = None;
        let slot = match self.engram.projections.get_mut(module) {
            Some(slots) => {
                let i = Engram::slot(&rows, slots.len());
                &mut slots[i]
            }
            None => &mut uncached,
        };
        // Gate values depend on the current residual. Only the projection of
        // the model's table rows is shared across positions and draft branches.
        if slot
            .as_ref()
            .is_some_and(|entry| entry.rows == rows && entry.round_input == self.q8_engram)
        {
            if let Some(profile) = &mut self.profile {
                profile.engram_projection_cache_hits += 1;
            }
        } else {
            let mut values = slot
                .take()
                .map_or_else(|| vec![0.0; (STREAMS + 1) * DIM], |entry| entry.values);
            let rounded = self.gpu.project_gathered_rows(
                self.model,
                ("per_layer_token_embd.weight", &rows),
                &block(layer, "engram_kv.weight"),
                &mut values,
                self.q8_engram,
            )?;
            *slot = Some(EngramProjection {
                rows,
                round_input: self.q8_engram,
                values,
            });
            if let Some(profile) = &mut self.profile {
                profile.engram_q8_1 += u64::from(rounded);
            }
        }
        let projected = &slot.as_ref().expect("Engram projection filled").values;
        Self::engram_gate(streams, projected, &self.engram.gate_weights[module]);
        Ok(())
    }

    fn engram_gate(streams: &mut [f32], projected: &[f32], gate_weights: &[f32]) {
        const { assert!(STREAMS.is_multiple_of(2)) };
        let (keys, value) = projected.split_at(STREAMS * DIM);
        let streams = streams.as_chunks_mut::<DIM>().0;
        let keys = keys.as_chunks::<DIM>().0;
        let weights = gate_weights.as_chunks::<DIM>().0;
        // Advance two streams together. Each of the six independent FP32
        // reductions still traverses the embedding in its original order.
        let mut dot = [-0.0f32; STREAMS];
        let mut stream_sq = [-0.0f32; STREAMS];
        let mut key_sq = [-0.0f32; STREAMS];
        for base in (0..STREAMS).step_by(2) {
            for j in 0..DIM {
                for i in base..base + 2 {
                    let x = streams[i][j];
                    let k = keys[i][j];
                    dot[i] += x * weights[i][j] * k;
                    stream_sq[i] += x * x;
                    key_sq[i] += k * k;
                }
            }
        }
        for (i, stream) in streams.iter_mut().enumerate() {
            let v = dot[i]
                * inverse_rms_from_sum(stream_sq[i], DIM)
                * inverse_rms_from_sum(key_sq[i], DIM)
                / (DIM as f32).sqrt();
            let gate = sigmoid(v.abs().max(1e-6).sqrt().copysign(v));
            for (dst, src) in stream.iter_mut().zip(value) {
                *dst += gate * src;
            }
        }
    }

    fn expert(&mut self, expert: &Expert<'_>, input: &[f32], output: &mut [f32]) -> io::Result<()> {
        let [(gate, gate_row), (up, up_row), (down, down_row)] = expert.sources;
        let mut hidden = self.matrix(gate, gate_row as usize, input, WIDTH)?;
        let up = self.matrix(up, up_row as usize, input, WIDTH)?;
        for (gate, up) in hidden.iter_mut().zip(up) {
            let value = gate.min(10.0);
            *gate = value * sigmoid(value) * up.clamp(-10.0, 10.0) * expert.scale;
        }
        self.gpu.rows(self.model, down, down_row, &hidden, output)
    }

    fn choose_experts(
        &mut self,
        layer: usize,
        input: ActivationRow<'_>,
    ) -> io::Result<[RouterChoice; TOP_EXPERTS]> {
        let gate = block(layer, "ffn_gate_inp.weight");
        let mut logits = [0.0; EXPERTS];
        let mut choices = [RouterChoice::default(); TOP_EXPERTS];
        let result =
            self.gpu
                .route_experts(self.model, (&gate, layer), input, &mut logits, &mut choices)?;
        match result {
            RouterResult::Selected => return Ok(choices),
            RouterResult::Ambiguous => {}
            RouterResult::Disabled => match input {
                ActivationRow::Host(input) => {
                    self.gpu.rows(self.model, &gate, 0, input, &mut logits)?
                }
                ActivationRow::Residual(row) => {
                    self.gpu
                        .residual_router_logits(self.model, &gate, row, &mut logits)?
                }
            },
        }
        let bias = self.vector(&block(layer, "exp_probs_b.bias"), EXPERTS)?;
        Ok(ranked_router_choices(&logits, &bias))
    }

    fn route(
        &mut self,
        layer: usize,
        input: ActivationRow<'_>,
    ) -> io::Result<[(usize, f32); TOP_EXPERTS]> {
        let choices = self.measure(
            |profile| &mut profile.router_ns,
            |state| state.choose_experts(layer, input),
        )?;
        Self::weighted_routes(choices)
    }

    fn weighted_routes(
        choices: [RouterChoice; TOP_EXPERTS],
    ) -> io::Result<[(usize, f32); TOP_EXPERTS]> {
        let ids = choices.map(|choice| choice.id as usize);
        if ids.iter().any(|&id| id >= EXPERTS) {
            return Err(invalid("router returned an invalid expert"));
        }
        let scores = choices.map(|choice| router_score(choice.logit));
        let total = scores.iter().sum::<f32>() + NORM_EPS;
        Ok(std::array::from_fn(|i| {
            (ids[i], ROUTE_SCALE * scores[i] / total)
        }))
    }

    fn record_routed_experts(&mut self, layer: usize, experts: &[(usize, f32)]) {
        if let Some(counts) = &mut self.routing_counts {
            for &(id, _) in experts {
                counts[layer][id] = counts[layer][id].saturating_add(1);
            }
        }
    }

    fn moe(&mut self, layer: usize, input: &[f32]) -> io::Result<Vec<f32>> {
        let routed = self.route(layer, ActivationRow::Host(input))?;
        self.record_routed_experts(layer, &routed);
        let names = LayerExperts::new(layer);
        let experts = std::array::from_fn::<_, { TOP_EXPERTS + 1 }, _>(|i| {
            if i == 0 {
                names.expert(None, 1.0)
            } else {
                let (id, scale) = routed[i - 1];
                names.expert(Some(id), scale)
            }
        });
        let edit_shared = self.ablation.as_ref().map(|edit| {
            move |output: &mut [f32]| {
                edit.project(layer, Output::SharedExpert, output);
            }
        });
        let mut output = vec![0.0; DIM];
        if self.gpu.sum_routed_experts(
            self.model,
            &experts,
            input.len(),
            &mut output,
            edit_shared,
        )? {
            return Ok(output);
        }
        let (shared, routed) = experts.split_first().expect("shared expert");
        self.expert(shared, input, &mut output)?;
        if let Some(edit) = &self.ablation {
            edit.project(layer, Output::SharedExpert, &mut output);
        }
        let mut contribution = vec![0.0; DIM];
        for expert in routed {
            self.expert(expert, input, &mut contribution)?;
            for (value, contribution) in output.iter_mut().zip(&contribution) {
                *value += contribution;
            }
        }
        Ok(output)
    }

    fn compression_pair(
        &mut self,
        input: ActivationRow<'_>,
        first: (&str, usize),
        second: Option<(&str, usize)>,
    ) -> io::Result<(Vec<f32>, Vec<f32>)> {
        match input {
            ActivationRow::Host(x) => {
                let a = self.matrix(first.0, 0, x, first.1)?;
                let b = if let Some((name, rows)) = second {
                    self.matrix(name, 0, x, rows)?
                } else {
                    Vec::new()
                };
                Ok((a, b))
            }
            ActivationRow::Residual(row) => {
                let mut values = match second {
                    Some(b) => self
                        .gpu
                        .residual_projections(self.model, row, &[first, b])?,
                    None => self.gpu.residual_projections(self.model, row, &[first])?,
                };
                let b = values.split_off(first.1);
                Ok((values, b))
            }
        }
    }

    fn update_compression(
        &mut self,
        layer: usize,
        position: usize,
        input: ActivationRow<'_>,
    ) -> io::Result<()> {
        let ratio = self.ratios[layer] as usize;
        let gate = block(layer, "attn_compressor_gate.weight");
        let (mut latent, score) = self.compression_pair(
            input,
            (&block(layer, "attn_compressor_kv.weight"), HEAD_DIM),
            (ratio == 2).then_some((gate.as_str(), HEAD_DIM)),
        )?;
        if ratio == 2 {
            #[cfg(feature = "hip")]
            self.restore_pending_pair(layer)?;
            let Some(PendingPair::Host((previous, gate))) = self.attention[layer].pending.take()
            else {
                self.attention[layer].pending = Some(PendingPair::Host((latent, score)));
                return Ok(());
            };
            for i in 0..HEAD_DIM {
                let weight = sigmoid(score[i] - gate[i]);
                latent[i] = previous[i] * (1.0 - weight) + latent[i] * weight;
            }
        }
        self.norm(&block(layer, "attn_compressor_norm.weight"), &mut latent)?;
        self.store_index_key(layer, position, &latent)?;
        rotary(
            &mut latent,
            &rotary_sin_cos(position + 1 - ratio, true, false),
        );
        self.attention[layer].compressed.push(latent);
        Ok(())
    }

    fn project_attention_input(
        &mut self,
        layer: usize,
        input: &[f32],
    ) -> io::Result<(Vec<f32>, Vec<f32>)> {
        let label = |key| block(layer, &format!("attn_{key}.weight"));
        let q_a = label("q_a");
        let q_b = label("q_b");
        let kv_name = label("kv");
        if self.paired_attention_input
            && let Some(mut output) = self.gpu.project_normalized_query_and_kv(
                self.model,
                [&q_a, &q_b, &kv_name],
                layer,
                (HEADS * HEAD_DIM, HEAD_DIM),
                input,
                NORM_EPS,
            )?
        {
            let kv = output.split_off(HEADS * HEAD_DIM);
            return Ok((output, kv));
        }
        let paired = if self.paired_attention_input {
            self.gpu
                .project_pair(self.model, (&q_a, QUERY_RANK), (&kv_name, HEAD_DIM), input)?
        } else {
            None
        };
        let (mut low_rank, kv) = if let Some(mut projected) = paired {
            let kv = projected.split_off(QUERY_RANK);
            (projected, Some(kv))
        } else {
            (self.matrix(&q_a, 0, input, QUERY_RANK)?, None)
        };
        self.norm(&label("q_a_norm"), &mut low_rank)?;
        let query = self.matrix(&q_b, 0, &low_rank, HEADS * HEAD_DIM)?;
        let kv = match kv {
            Some(kv) => kv,
            None => self.matrix(&kv_name, 0, input, HEAD_DIM)?,
        };
        Ok((query, kv))
    }

    fn attend(
        &mut self,
        layer: usize,
        position: usize,
        input: &[f32],
        phases: &RotaryPhases,
    ) -> io::Result<Vec<f32>> {
        if self.gpu.attention_cache_bytes() != 0 {
            return self.attend_on_device(layer, position, input, phases);
        }
        let label = |key| block(layer, &format!("attn_{key}.weight"));
        let (query, mut kv) = self.project_attention_input(layer, input)?;
        self.norm(&label("kv_a_norm"), &mut kv)?;
        let compressed = self.ratios[layer] != 0;
        rotary(&mut kv, &phases.forward);
        self.attention[layer].local.push(kv);
        if compressed && self.sources[layer] == layer {
            self.update_compression(layer, position, ActivationRow::Host(input))?;
        }

        let sink = self.vector(&label("sinks"), HEADS)?;
        let local = &self.attention[layer].local;
        let end = position + 1;
        let raw = &local[end.saturating_sub(SLIDING_WINDOW)..end];
        let extra = if compressed {
            let rows = &self.attention[self.sources[layer]].compressed;
            // In layer-major prefill, the shared source may already have later positions.
            &rows[..rows.len().min((position + 1) / self.ratios[layer] as usize)]
        } else {
            &[]
        };
        let heads_started = self.profile.is_some().then(Instant::now);
        let mut attended = vec![0.0; HEADS * HEAD_DIM];
        let workers = self.gpu.cpu_workers().filter(|_| {
            self.parallel_attention && raw.len() + extra.len() >= PARALLEL_ATTENTION_MIN_ROWS
        });
        AttentionHeads {
            raw,
            compressed: extra,
            sink: &sink,
            phases,
        }
        .compute(&query, &mut attended, workers, self.grouped_attention_heads);
        if let (Some(profile), Some(started)) = (&mut self.profile, heads_started) {
            profile.attention_heads_ns += elapsed_ns(started);
            profile.parallel_attention_layers += usize::from(workers.is_some());
            profile.grouped_attention_head_layers += usize::from(self.grouped_attention_heads);
        }
        let output_a = label("output_a");
        let output_b = label("output_b");
        let mut output = vec![0.0; DIM];
        if self.grouped_attention_output
            && self.gpu.project_grouped(
                self.model,
                (&output_a, &output_b),
                (GROUPS, OUT_RANK),
                &attended,
                &mut output,
            )?
        {
            return Ok(output);
        }
        let mut projected = Vec::with_capacity(GROUPS * OUT_RANK);
        for (group, heads) in attended.chunks_exact(HEADS / GROUPS * HEAD_DIM).enumerate() {
            projected.extend(self.matrix(&output_a, group * OUT_RANK, heads, OUT_RANK)?);
        }
        self.gpu
            .rows(self.model, &output_b, 0, &projected, &mut output)?;
        Ok(output)
    }

    fn attend_on_device(
        &mut self,
        layer: usize,
        position: usize,
        input: &[f32],
        phases: &RotaryPhases,
    ) -> io::Result<Vec<f32>> {
        let compression = self.prepare_device_compression(layer, position, input)?;
        let (forward, inverse) = phases.device_pairs();
        let mut output = vec![0.0; DIM];
        self.gpu.attend_on_device(
            compression.step(layer, position, &forward, &inverse),
            input,
            &mut output,
            NORM_EPS,
        )?;
        Ok(output)
    }

    fn prepare_device_compression(
        &mut self,
        layer: usize,
        position: usize,
        input: &[f32],
    ) -> io::Result<DeviceCompression> {
        self.prepare_compression_from(layer, position, ActivationRow::Host(input))
    }

    fn prepare_compression_from(
        &mut self,
        layer: usize,
        position: usize,
        input: ActivationRow<'_>,
    ) -> io::Result<DeviceCompression> {
        let source = self.sources[layer];
        let previous = self.attention[source].compressed.len();
        let compressed = self.ratios[layer] != 0;
        if compressed && source == layer {
            self.update_compression(layer, position, input)?;
        }
        let rows = self.attention[source].compressed.len();
        let visible = if compressed {
            rows.min((position + 1) / self.ratios[layer] as usize)
        } else {
            0
        };
        let selected = self.select_rows(layer, position, input, visible)?;
        // The GPU owns committed values. Only the count must survive draft rollback.
        let appended = (rows > previous)
            .then(|| std::mem::take(&mut self.attention[source].compressed[previous]));
        Ok(DeviceCompression {
            visible,
            selected,
            appended,
        })
    }

    /// Start an independent sequence, retaining resident weights and expert caches.
    fn reset_sequence(&mut self) {
        self.history.clear();
        self.images.clear();
        self.verification_output_pairs = 0;
        for state in &mut self.attention {
            state.local.clear();
            state.compressed.clear();
            state.pending = None;
        }
        // Device KV and DSpark features are indexed by position and overwritten before use.
    }

    /// Adds one token to the caches. Request logits only on a step that will sample.
    pub fn forward(&mut self, token: u32, logits: bool) -> io::Result<Option<Vec<f32>>> {
        if self.uses_gpu_residual() {
            return self.forward_residual(token, logits);
        }
        let state = self.forward_host(token)?;
        if logits {
            self.token_logits(OutputHeadInput::Streams(&state))
                .map(Some)
        } else {
            Ok(None)
        }
    }

    fn forward_pick(&mut self, token: u32) -> io::Result<u32> {
        if self.uses_gpu_residual() {
            self.run_residual_window(&[token], None)?;
            return self.pick_token(OutputHeadInput::Residual(0));
        }
        let state = self.forward_host(token)?;
        self.pick_token(OutputHeadInput::Streams(&state))
    }

    fn forward_host(&mut self, token: u32) -> io::Result<TokenState> {
        self.validate_tokens(&[token])?;
        let position = self.history.len();
        self.history.push(token);
        let mut state = self.start_token(token, position)?;
        for layer in 0..LAYERS {
            self.check_cancelled()?;
            let (mix, input) = self.prepare_layer(layer, position, &mut state)?;
            let update = self.measure(
                |p| &mut p.moe_ns,
                |model| {
                    if model.expert_mode != ExpertMode::Fp32 {
                        model.prefill_moe(layer, &input, false)
                    } else {
                        model.moe(layer, &input)
                    }
                },
            )?;
            self.finish_layer(&mut state, &mix, &update);
            self.capture_dspark(layer, position, &state.streams);
        }
        Ok(state)
    }

    // Check only between complete layers, never during a cache upload or kernel.
    fn check_cancelled(&self) -> io::Result<()> {
        if self.cancelled.load(Ordering::Relaxed) {
            return Err(io::ErrorKind::Interrupted.into());
        }
        Ok(())
    }

    fn validate_tokens(&self, tokens: &[u32]) -> io::Result<()> {
        if tokens.len() > self.context - self.history.len()
            || tokens.iter().any(|&token| token as usize >= VOCAB)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "DS token or context out of range",
            ));
        }
        Ok(())
    }

    fn start_token(&mut self, token: u32, position: usize) -> io::Result<TokenState> {
        if self.context > 512 && !self.gpu.has_fp16_kv() {
            return Err(invalid("long contexts require FP16 GPU attention"));
        }
        let streams = self.measure(
            |p| &mut p.embedding_ns,
            |model| {
                if let Some(image) = model.images.get(&position) {
                    return Ok(image.repeat(STREAMS));
                }
                model
                    .unpack("token_embd.weight", token as u64, DIM)
                    .map(|values| values.repeat(STREAMS))
            },
        )?;
        let phases = self.measure(
            |p| &mut p.attention_ns,
            |_| {
                [
                    RotaryPhases::new(position, false),
                    RotaryPhases::new(position, true),
                ]
            },
        );
        Ok(TokenState {
            streams,
            pre: [1.0, 0.0, 0.0, 0.0],
            phases,
        })
    }

    fn prepare_layer(
        &mut self,
        layer: usize,
        position: usize,
        state: &mut TokenState,
    ) -> io::Result<(Mix, Vec<f32>)> {
        let (attn_mix, input) = self.start_layer_attention(layer, position, state)?;
        let update = self.measure(
            |p| &mut p.attention_ns,
            |model| {
                let compressed = usize::from(model.ratios[layer] != 0);
                model.attend(layer, position, &input, &state.phases[compressed])
            },
        )?;
        self.finish_layer_attention(layer, state, &attn_mix, update)
    }

    fn start_layer_attention(
        &mut self,
        layer: usize,
        position: usize,
        state: &mut TokenState,
    ) -> io::Result<(Mix, Vec<f32>)> {
        if let Some(module) = self
            .engram
            .layers
            .iter()
            .position(|&value| value == layer as u64)
        {
            self.measure(
                |p| &mut p.engram_ns,
                |model| model.apply_engram(layer, module, position, &mut state.streams),
            )?;
        }

        self.measure(
            |p| &mut p.connections_and_norm_ns,
            |model| model.mix_input(layer, "attn", &state.streams, &state.pre),
        )
    }

    fn finish_layer_attention(
        &mut self,
        layer: usize,
        state: &mut TokenState,
        attn_mix: &Mix,
        mut update: Vec<f32>,
    ) -> io::Result<(Mix, Vec<f32>)> {
        if let Some(edit) = &self.ablation {
            edit.project(layer, Output::Attention, &mut update);
        }
        self.measure(
            |p| &mut p.connections_and_norm_ns,
            |model| {
                attn_mix.expand(&update, &mut state.streams);
                model.mix_input(layer, "ffn", &state.streams, &attn_mix.pre)
            },
        )
    }

    fn finish_layer(&mut self, state: &mut TokenState, mix: &Mix, update: &[f32]) {
        self.measure(
            |p| &mut p.connections_and_norm_ns,
            |_| mix.expand(update, &mut state.streams),
        );
        state.pre = mix.pre;
    }

    fn token_logits(&mut self, input: OutputHeadInput<'_>) -> io::Result<Vec<f32>> {
        self.read_output_head(input, |gpu| {
            let mut logits = vec![0.0; VOCAB];
            gpu.download(&mut logits)?;
            Ok(logits)
        })
    }

    fn pick_token(&mut self, input: OutputHeadInput<'_>) -> io::Result<u32> {
        self.read_output_head(input, |gpu| gpu.select_output(VOCAB, 0))
    }

    fn read_output_head<T>(
        &mut self,
        input: OutputHeadInput<'_>,
        read: impl FnOnce(&mut PackedMatvec) -> io::Result<T>,
    ) -> io::Result<T> {
        self.measure(
            |p| &mut p.output_head_ns,
            |model| {
                let mut hidden = match input {
                    OutputHeadInput::Streams(state) => Mix::collapse(&state.streams, &state.pre),
                    OutputHeadInput::Residual(row) => {
                        let mut hidden = vec![0.0; DIM];
                        model.gpu.read_residual_output(row, &mut hidden)?;
                        hidden
                    }
                };
                model.norm("output_norm.weight", &mut hidden)?;
                let rounded = model.q8_output_head
                    && model
                        .gpu
                        .enqueue_rows_q8(model.model, "output.weight", &hidden, VOCAB)?;
                if !rounded {
                    model
                        .gpu
                        .enqueue_rows(model.model, "output.weight", 0, &hidden, VOCAB)?;
                }
                if let Some(profile) = &mut model.profile {
                    profile.output_head_q8_1 += u64::from(rounded);
                }
                read(&mut model.gpu)
            },
        )
    }
}

struct DeviceCompression {
    visible: usize,
    appended: Option<Vec<f32>>,
    selected: Option<Vec<u32>>,
}

impl DeviceCompression {
    fn step<'a>(
        &'a self,
        layer: usize,
        position: usize,
        forward: &'a [[f32; 2]; ROTARY / 2],
        inverse: &'a [[f32; 2]; ROTARY / 2],
    ) -> AttentionStep<'a> {
        AttentionStep {
            layer,
            position,
            compressed_rows: self.visible,
            new_compressed: self.appended.as_deref(),
            device_selected: self.visible > 512 && self.selected.is_none(),
            selected: self.selected.as_deref(),
            forward,
            inverse,
        }
    }
}

enum OutputHeadInput<'a> {
    Streams(&'a TokenState),
    Residual(usize),
}

struct TokenState {
    streams: Vec<f32>,
    pre: [f32; STREAMS],
    phases: [RotaryPhases; 2],
}

type RotarySinCos = [(f32, f32); ROTARY / 2];

struct RotaryPhases {
    forward: RotarySinCos,
    inverse: RotarySinCos,
}

impl RotaryPhases {
    fn new(position: usize, compressed: bool) -> Self {
        Self {
            forward: rotary_sin_cos(position, compressed, false),
            inverse: rotary_sin_cos(position, compressed, true),
        }
    }

    fn device_pairs(&self) -> ([[f32; 2]; ROTARY / 2], [[f32; 2]; ROTARY / 2]) {
        (
            self.forward.map(|(sin, cos)| [sin, cos]),
            self.inverse.map(|(sin, cos)| [sin, cos]),
        )
    }
}

fn rotary_sin_cos(position: usize, compressed: bool, inverse: bool) -> RotarySinCos {
    let base: f32 = if compressed { 160000.0 } else { 10000.0 };
    let corrected = |rotations: f32| {
        ROTARY as f32 * (65536.0 / (rotations * std::f32::consts::TAU)).ln() / (2.0 * base.ln())
    };
    let low = corrected(32.0_f32).floor().max(0.0);
    let high = corrected(1.0_f32).ceil().min((ROTARY - 1) as f32);
    let position = position as f32 * if inverse { -1.0 } else { 1.0 };
    std::array::from_fn(|i| {
        let mut frequency = base.powf(-((2 * i) as f32) / ROTARY as f32);
        if compressed {
            let ramp = ((i as f32 - low) / (high - low).max(1e-3)).clamp(0.0, 1.0);
            frequency *= 1.0 - ramp + ramp / 16.0;
        }
        (position * frequency).sin_cos()
    })
}

fn rotary(row: &mut [f32], sin_cos: &RotarySinCos) {
    let start = row.len() - ROTARY;
    for (pair, &(sin, cos)) in row[start..].chunks_exact_mut(2).zip(sin_cos) {
        let [a, b] = [pair[0], pair[1]];
        pair[0] = a * cos - b * sin;
        pair[1] = a * sin + b * cos;
    }
}

#[test]
fn engram_gate_preserves_separate_reductions() {
    let mut seed = 731u32;
    let mut values = |n: usize| {
        (0..n)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                seed as i32 as f32 / 2147483648.0
            })
            .collect::<Vec<_>>()
    };
    let mut streams = values(STREAMS * DIM);
    streams[..DIM].fill(0.);
    let weights = values(STREAMS * DIM);
    let projected = values((STREAMS + 1) * DIM);
    let mut expected = streams.clone();
    let value = &projected[STREAMS * DIM..];
    for ((row, key), weight) in expected
        .chunks_exact_mut(DIM)
        .zip(projected.chunks_exact(DIM))
        .zip(weights.chunks_exact(DIM))
    {
        let dot = (0..DIM).map(|i| row[i] * weight[i] * key[i]).sum::<f32>()
            * inverse_rms(row)
            * inverse_rms(key)
            / (DIM as f32).sqrt();
        let gate = sigmoid(dot.abs().max(1e-6).sqrt().copysign(dot));
        for (x, &v) in row.iter_mut().zip(value) {
            *x += gate * v;
        }
    }
    DeepSeek41::engram_gate(&mut streams, &projected, &weights);
    for (actual, original) in streams.iter().zip(expected) {
        assert_eq!(actual.to_bits(), original.to_bits());
    }
}
