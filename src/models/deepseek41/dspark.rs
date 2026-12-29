//! DeepSeek V4.1 DSpark checkpoint, context, and candidate generation.

use std::{io, path::Path};

use crate::gguf::{Gguf, Tensor, TensorType, Value, decode_f16};
use crate::packed_gpu::{
    AttentionGeometry, AttentionLayer, DeviceRotaryPhases, ExpertInputs, PackedMatvec, PrefillUse,
    RoutedCacheProfile, RouterChoice, WeightCacheBudget,
};

use super::{
    CONTEXT, DIM, DeepSeek41, GROUPS, HEAD_DIM, HEADS, LAYERS, LayerExperts, MAX_CONTEXT, MIX_EPS,
    MIX_SIZE, Mix, NORM_EPS, OUT_RANK, QUERY_RANK, RotaryPhases, SLIDING_WINDOW, STREAMS, VOCAB,
    WIDTH, apply_rms, block, invalid, inverse_rms_from_sum, prefill::expert_plan, router_score,
    sigmoid,
};

const ARCH: &str = "deepseek41-dflash-draft";
const STAGES: usize = 3;
pub(super) const CAPTURE_ROWS: usize = 3 * SLIDING_WINDOW;
pub const BLOCK: usize = 5;
const COMMIT_ROWS: usize = BLOCK + 1;
pub(super) const DEFAULT_CONFIDENCE: f32 = 0.6;
const EXPERTS: usize = 128;
const TOP: usize = 3;
const ROUTES: usize = TOP + 1;
const MARKOV: usize = 256;
const CONTEXT_PROJECTION: &str = "dflash.fc.weight";
const CONTEXT_NORM: &str = "dflash.hidden_norm.weight";
const MARKOV_INPUT: &str = "dflash.dspark.markov.w1";
const MARKOV_OUTPUT: &str = "dflash.dspark.markov.w2";

pub struct DraftCheckpoint {
    model: Gguf,
    pub capture_layers: [usize; STAGES],
    pub mask_token: u32,
}

pub(super) struct TargetCapture {
    layers: [usize; STAGES],
    pub(super) features: Vec<f32>,
    mask_token: u32,
    mask_streams: Vec<f32>,
}

impl TargetCapture {
    // Download a contiguous suffix once per capture layer. The host ring
    // interleaves stages, while the GPU scratch contains one stage at a time.
    pub(super) fn capture_batch(
        &mut self,
        gpu: &mut PackedMatvec,
        layer: usize,
        start: usize,
        rows: usize,
        scratch: &mut [f32],
    ) -> io::Result<()> {
        let Some(stage) = self.layers.iter().position(|&l| l == layer) else {
            return Ok(());
        };
        let first = rows.saturating_sub(CAPTURE_ROWS);
        let values = &mut scratch[..(rows - first) * DIM];
        gpu.read_residual_means(first, values)?;
        for (i, row) in values.chunks_exact(DIM).enumerate() {
            let offset = (((start + first + i) % CAPTURE_ROWS) * STAGES + stage) * DIM;
            self.features[offset..offset + DIM].copy_from_slice(row);
        }
        Ok(())
    }

    pub(super) fn row(&mut self, layer: usize, position: usize) -> Option<&mut [f32; DIM]> {
        let index = self
            .layers
            .iter()
            .position(|&candidate| candidate == layer)?;
        let offset = ((position % CAPTURE_ROWS) * STAGES + index) * DIM;
        self.features.get_mut(offset..offset + DIM)?.try_into().ok()
    }
}

impl DeepSeek41<'_> {
    /// Capture the target's residual features from the first token of the sequence.
    pub fn enable_dspark_capture(&mut self, draft: &DraftCheckpoint) -> io::Result<()> {
        if !self.history.is_empty() {
            return Err(invalid("enable DSpark capture before processing tokens"));
        }
        let mask_streams = self
            .unpack("token_embd.weight", u64::from(draft.mask_token), DIM)?
            .repeat(STREAMS);
        self.dspark_capture = Some(TargetCapture {
            layers: draft.capture_layers,
            features: vec![0.0; self.context.min(CAPTURE_ROWS) * STAGES * DIM],
            mask_token: draft.mask_token,
            mask_streams,
        });
        self.engram.reserve_projections();
        self.gpu.enable_recent_expert_windows();
        Ok(())
    }

    pub(super) fn enable_dspark_output_window(&mut self) -> io::Result<()> {
        self.dspark_output_window =
            self.gpu
                .reserve_resident_output_window(self.model, "output.weight", DIM, VOCAB)?;
        Ok(())
    }

    pub(super) fn capture_dspark(&mut self, layer: usize, position: usize, streams: &[f32]) {
        if let Some(output) = self
            .dspark_capture
            .as_mut()
            .and_then(|capture| capture.row(layer, position))
        {
            let ([a, b, c, d], []) = streams.as_chunks::<DIM>() else {
                unreachable!("four residual streams")
            };
            for i in 0..DIM {
                output[i] = 0.25 * (a[i] + b[i] + c[i] + d[i]);
            }
        }
    }
}

mod upstream;

fn capture_layers(layers: &[Value], upstream: bool) -> io::Result<[usize; STAGES]> {
    if layers.len() != STAGES {
        return Err(invalid("DSpark needs three capture layers"));
    }
    let mut result = [0; STAGES];
    // llama.cpp records the next layer's input. Hayase captures the
    // preceding layer's output. See https://github.com/ggml-org/llama.cpp/blob/master/conversion/deepseek.py
    for (out, value) in result.iter_mut().zip(layers) {
        *out = value
            .as_u64()
            .and_then(|id| id.checked_sub(u64::from(upstream)))
            .filter(|&layer| layer < (LAYERS - 1) as u64)
            .ok_or_else(|| invalid("DSpark capture layer outside target"))? as usize;
    }
    if !result.windows(2).all(|pair| pair[0] < pair[1]) {
        return Err(invalid("DSpark capture layers must be strictly increasing"));
    }
    Ok(result)
}

#[test]
fn dflash_layers_select_the_same_hidden_states() {
    let ids = |values: [u64; 3]| values.map(Value::Unsigned);
    assert_eq!(
        capture_layers(&ids([37, 38, 39]), true).unwrap(),
        capture_layers(&ids([36, 37, 38]), false).unwrap()
    );
    for invalid in [[0, 1, 2], [37, 38, 38], [37, 38, 40]] {
        assert!(capture_layers(&ids(invalid), true).is_err());
    }
}

impl DraftCheckpoint {
    pub fn open(path: &Path) -> io::Result<Self> {
        let mut model = Gguf::open(path)?;
        let arch = model
            .metadata
            .get("general.architecture")
            .and_then(Value::as_str)
            .filter(|&arch| matches!(arch, ARCH | "dflash"))
            .ok_or_else(|| invalid("expected a DeepSeek V4.1 DSpark draft GGUF"))?;
        let upstream = arch == "dflash";
        let meta = |key: &str| model.metadata.get(&format!("{arch}.{key}"));
        let specific: &[(&str, usize)] = if upstream {
            &[
                ("block_size", BLOCK),
                ("expert_gating_func", 4),
                ("feed_forward_length", WIDTH),
            ]
        } else {
            &[
                ("vocab_size", VOCAB),
                ("hash_layer_count", 0),
                ("dflash.block_size", BLOCK),
                ("dflash.head_hc_enabled", 0),
                ("dflash.dspark.enabled", 1),
                ("dflash.dspark.markov_rank", MARKOV),
                ("dflash.dspark.confidence_dim", DIM + MARKOV),
            ]
        };
        for (key, required) in [
            ("block_count", STAGES),
            ("embedding_length", DIM),
            ("attention.head_count", HEADS),
            ("attention.head_count_kv", 1),
            ("attention.key_length", HEAD_DIM),
            ("attention.value_length", HEAD_DIM),
            ("attention.q_lora_rank", QUERY_RANK),
            ("attention.output_group_count", GROUPS),
            ("attention.output_lora_rank", OUT_RANK),
            ("attention.sliding_window", SLIDING_WINDOW),
            ("rope.dimension_count", super::ROTARY),
            ("expert_count", EXPERTS),
            ("expert_used_count", TOP),
            ("expert_shared_count", 1),
            ("expert_feed_forward_length", WIDTH),
            ("hyper_connection.count", STREAMS),
            ("hyper_connection.sinkhorn_iterations", 20),
        ]
        .into_iter()
        .chain(specific.iter().copied())
        {
            if meta(key).and_then(Value::as_u64) != Some(required as u64) {
                return Err(invalid(format!("unsupported DSpark setting {key}")));
            }
        }
        if !matches!(meta("attention.layer_norm_rms_epsilon"),
            Some(Value::Float(epsilon)) if *epsilon as f32 == super::NORM_EPS)
        {
            return Err(invalid("unsupported DSpark RMS epsilon"));
        }
        for (key, expected) in [
            ("rope.freq_base", 10000.0),
            ("hyper_connection.epsilon", MIX_EPS),
            ("expert_weights_scale", 1.5),
        ] {
            match meta(key) {
                Some(Value::Float(value)) if *value as f32 == expected => (),
                None if !upstream => (),
                _ => return Err(invalid(format!("unsupported DSpark setting {key}"))),
            }
        }

        let (mask, layers) = if upstream {
            (
                model.metadata.get("tokenizer.ggml.mask_token_id"),
                meta("target_layers"),
            )
        } else {
            if meta("expert_gating_func").and_then(Value::as_str) != Some("sqrtsoftplus") {
                return Err(invalid("unsupported DSpark expert gating function"));
            }
            if !matches!(meta("swiglu_clamp_exp"), None | Some(Value::Float(10.))) {
                return Err(invalid("unsupported DSpark setting swiglu_clamp_exp"));
            }
            (
                meta("dflash.mask_token_id"),
                meta("dflash.capture_layer_ids"),
            )
        };
        let mask_token = mask
            .and_then(Value::as_u64)
            .filter(|&id| id < VOCAB as u64)
            .ok_or_else(|| invalid("invalid DSpark mask token"))? as u32;
        let Some(Value::Array(layers)) = layers else {
            return Err(invalid("missing DSpark capture layers"));
        };
        let capture_layers = capture_layers(layers, upstream)?;
        if upstream {
            upstream::normalize(&mut model)?;
        }
        use TensorType::{Bf16, F16, F32, MxFp4, Q2K, Q4K, Q8_0};
        // The context projection selects the batch path for all DFlash KV stages.
        let projections: &[TensorType] = if upstream {
            match model.tensor(CONTEXT_PROJECTION)?.kind {
                Q8_0 => &[Q8_0],
                Bf16 => &[Bf16],
                _ => return Err(invalid("expected BF16 or Q8_0 DFlash projections")),
            }
        } else {
            &[Q4K, Q8_0]
        };
        let experts: &[TensorType] = if upstream { &[MxFp4] } else { &[Q2K] };
        let mix: &[TensorType] = if upstream { &[F32] } else { &[F16] };
        let markov: &[TensorType] = if upstream { &[Bf16] } else { &[F16] };
        let confidence: &[TensorType] = if upstream { &[F32] } else { &[F16] };
        for stage in 0..STAGES {
            for (name, columns, rows) in [
                ("attn_q_a.weight", DIM, QUERY_RANK),
                ("attn_q_b.weight", QUERY_RANK, HEADS * HEAD_DIM),
                ("attn_kv.weight", DIM, HEAD_DIM),
                (
                    "attn_output_a.weight",
                    HEADS / GROUPS * HEAD_DIM,
                    GROUPS * OUT_RANK,
                ),
                ("attn_output_b.weight", GROUPS * OUT_RANK, DIM),
                ("ffn_gate_shexp.weight", DIM, WIDTH),
                ("ffn_up_shexp.weight", DIM, WIDTH),
                ("ffn_down_shexp.weight", WIDTH, DIM),
            ] {
                check_tensor(&model, &block(stage, name), &[columns, rows], projections)?;
            }
            for (name, width) in [
                ("attn_q_a_norm.weight", QUERY_RANK),
                ("attn_kv_a_norm.weight", HEAD_DIM),
                ("attn_norm.weight", DIM),
                ("ffn_norm.weight", DIM),
                ("attn_sinks.weight", HEADS),
                ("exp_probs_b.bias", EXPERTS),
            ] {
                check_tensor(&model, &block(stage, name), &[width], &[F32])?;
            }
            check_tensor(
                &model,
                &block(stage, "ffn_gate_inp.weight"),
                &[DIM, EXPERTS],
                &[F32],
            )?;
            for part in ["attn", "ffn"] {
                check_tensor(
                    &model,
                    &block(stage, &format!("hc_{part}_fn.weight")),
                    &[STREAMS * DIM, MIX_SIZE],
                    mix,
                )?;
                check_tensor(
                    &model,
                    &block(stage, &format!("hc_{part}_scale.weight")),
                    &[3],
                    &[F32],
                )?;
                check_tensor(
                    &model,
                    &block(stage, &format!("hc_{part}_base.weight")),
                    &[MIX_SIZE],
                    &[F32],
                )?;
            }
            for (name, columns, rows) in [
                ("ffn_gate_exps.weight", DIM, WIDTH),
                ("ffn_up_exps.weight", DIM, WIDTH),
                ("ffn_down_exps.weight", WIDTH, DIM),
            ] {
                check_tensor(
                    &model,
                    &block(stage, name),
                    &[columns, rows, EXPERTS],
                    experts,
                )?;
            }
        }
        check_tensor(
            &model,
            CONTEXT_PROJECTION,
            &[STAGES * DIM, DIM],
            projections,
        )?;
        check_tensor(&model, CONTEXT_NORM, &[DIM], &[F32])?;
        check_tensor(&model, "output_norm.weight", &[DIM], &[F32])?;
        for name in [MARKOV_INPUT, MARKOV_OUTPUT] {
            check_tensor(&model, name, &[MARKOV, VOCAB], markov)?;
        }
        check_tensor(
            &model,
            "dflash.dspark.confidence.weight",
            &[DIM + MARKOV],
            confidence,
        )?;
        if !upstream {
            check_tensor(&model, "dflash.dspark.confidence.bias", &[1], &[F32])?;
        }
        Ok(Self {
            model,
            capture_layers,
            mask_token,
        })
    }

    /// Reserve the drafter and its routed-expert cache before generation starts.
    pub fn drafter(&self, expert_cache_bytes: usize) -> io::Result<Drafter<'_>> {
        self.drafter_for_context(expert_cache_bytes, CONTEXT, false)
    }

    pub(super) fn drafter_for_context(
        &self,
        expert_cache_bytes: usize,
        context: usize,
        warm: bool,
    ) -> io::Result<Drafter<'_>> {
        if !(CONTEXT..=MAX_CONTEXT).contains(&context) {
            return Err(invalid("unsupported DSpark context length"));
        }
        let names: [LayerExperts; STAGES] = std::array::from_fn(LayerExperts::new);
        let routed = names
            .each_ref()
            .map(|stage| stage.routed.each_ref().map(String::as_str));
        let mixes: [[String; 2]; STAGES] = std::array::from_fn(|stage| {
            ["attn", "ffn"].map(|part| block(stage, &format!("hc_{part}_fn.weight")))
        });
        let routers: [String; STAGES] =
            std::array::from_fn(|stage| block(stage, "ffn_gate_inp.weight"));
        let dense = std::iter::once(MARKOV_OUTPUT)
            .chain(mixes.iter().flatten().map(String::as_str))
            .chain(routers.iter().map(String::as_str))
            .chain(
                names
                    .iter()
                    .flat_map(|stage| stage.shared.iter().map(String::as_str)),
            );
        let mut context =
            self.context_projector(dense, &routed, expert_cache_bytes, context, warm)?;

        let mut parameters = Vec::with_capacity(STAGES);
        let mut biases = Vec::with_capacity(STAGES * EXPERTS);
        for (stage, ((experts, router), [attn, ffn])) in
            names.into_iter().zip(routers).zip(mixes).enumerate()
        {
            biases.extend(context.vector(&block(stage, "exp_probs_b.bias"), EXPERTS)?);
            parameters.push(DraftStage {
                experts,
                router,
                attention: DraftMix::load(&mut context, stage, "attn", attn)?,
                feed_forward: DraftMix::load(&mut context, stage, "ffn", ffn)?,
            });
        }
        context.gpu.reserve_router(&biases, TOP)?;
        context.gpu.reserve_router_window(BLOCK)?;
        let head_norm = context.vector("output_norm.weight", DIM)?;
        let confidence = context.vector("dflash.dspark.confidence.weight", DIM + MARKOV)?;
        let confidence_bias = if self
            .model
            .tensors
            .contains_key("dflash.dspark.confidence.bias")
        {
            context.vector("dflash.dspark.confidence.bias", 1)?[0]
        } else {
            0.
        };
        Ok(Drafter {
            heat: None,
            rows: DraftRows::new(),
            skipped_routes: 0,
            output_pairs: 0,
            host_markov_rows: 0,
            skipped_context_rows: 0,
            context,
            stages: parameters,
            biases,
            head_norm,
            confidence,
            confidence_bias,
            capture_layers: self.capture_layers,
            mask_token: self.mask_token,
        })
    }

    fn context_projector<'a>(
        &'a self,
        dense: impl IntoIterator<Item = impl AsRef<str>>,
        routed: &[[&str; 3]; STAGES],
        expert_cache_bytes: usize,
        context: usize,
        warm: bool,
    ) -> io::Result<ContextProjector<'a>> {
        let query = |stage| {
            ["attn_q_a.weight", "attn_q_b.weight", "attn_kv.weight"].map(|name| block(stage, name))
        };
        let projection =
            |stage| ["attn_output_a.weight", "attn_output_b.weight"].map(|name| block(stage, name));
        let queries: [_; STAGES] = std::array::from_fn(query);
        let projections: [_; STAGES] = std::array::from_fn(projection);
        let dense = dense.into_iter().collect::<Vec<_>>();
        let names = std::iter::once(CONTEXT_PROJECTION)
            .chain(queries.iter().flatten().map(String::as_str))
            .chain(projections.iter().flatten().map(String::as_str))
            .chain(dense.iter().map(AsRef::as_ref))
            .collect::<Vec<_>>();
        let bytes = names.iter().try_fold(0_usize, |bytes, name| {
            let tensor = self.model.tensor(name)?;
            // The resident weight cache rounds FP32 mixing weights to BF16.
            let rounded = tensor.kind == TensorType::F32 && name.ends_with("_fn.weight");
            let size = if rounded {
                tensor.bytes / 2
            } else {
                tensor.bytes
            };
            Ok::<_, io::Error>(bytes.next_multiple_of(256) + size as usize)
        })?;
        let max_matrix = self.model.tensor(routed[0][0])?.bytes as usize / EXPERTS;
        let input_values = (BLOCK * DIM * STREAMS).max(HEADS * HEAD_DIM);
        let mut gpu = PackedMatvec::new(max_matrix, input_values, VOCAB)?
            .with_expert_scratch(WIDTH, max_matrix, ROUTES)?;
        gpu.reserve_prefill(BLOCK, DIM, true)?;
        gpu.set_fused_expert_gate_up(true);
        let budget = bytes
            .next_multiple_of(256)
            .checked_add(expert_cache_bytes)
            .ok_or_else(|| invalid("DSpark VRAM budget overflow"))?;
        let mut gpu = gpu.with_weight_cache_rounding(
            &self.model,
            names,
            routed,
            RoutedCacheProfile {
                warm,
                ..Default::default()
            },
            WeightCacheBudget {
                limit: Some(budget),
                ..Default::default()
            },
            |name| name.ends_with("_fn.weight"),
        )?;
        if gpu.resident_weight_bytes() != bytes {
            return Err(io::Error::new(
                io::ErrorKind::OutOfMemory,
                "DSpark dense weights do not fit in VRAM",
            ));
        }
        gpu.enable_resident_expert_batch(DIM)?;
        gpu.reserve_attention_output_q8((COMMIT_ROWS * STAGES * DIM).max(HEADS * HEAD_DIM))?;
        gpu.reserve_query_q8_input(DIM)?;
        gpu.set_fused_paired_projections(true);
        let mut norm = vec![0.0; DIM];
        gpu.unpack_row(&self.model, CONTEXT_NORM, 0, &mut norm)?;
        let mut definitions = Vec::with_capacity(STAGES);
        let mut query_norms = vec![0.0; STAGES * QUERY_RANK];
        for (stage, rank_norm) in query_norms.chunks_exact_mut(QUERY_RANK).enumerate() {
            gpu.unpack_row(
                &self.model,
                &block(stage, "attn_q_a_norm.weight"),
                0,
                rank_norm,
            )?;
            let mut kv_norm = vec![0.0; HEAD_DIM];
            gpu.unpack_row(
                &self.model,
                &block(stage, "attn_kv_a_norm.weight"),
                0,
                &mut kv_norm,
            )?;
            let mut sink = vec![0.0; HEADS];
            gpu.unpack_row(
                &self.model,
                &block(stage, "attn_sinks.weight"),
                0,
                &mut sink,
            )?;
            definitions.push(AttentionLayer {
                query: queries[stage].clone(),
                projection: projections[stage].clone(),
                kv_norm,
                sink,
                compressed_source: None,
            });
        }
        gpu.reserve_query_norms(&query_norms, QUERY_RANK)?;
        gpu.reserve_attention(
            &self.model,
            AttentionGeometry {
                input: DIM,
                heads: HEADS,
                width: HEAD_DIM,
                rows: context + BLOCK,
                local_window: SLIDING_WINDOW,
                grouped_output: (GROUPS, OUT_RANK),
                half_kv: true,
            },
            &definitions,
            &[],
        )?;
        gpu.reserve_attention_block(BLOCK)?;
        // The scalar block path can still run if there is no room for the pair scratch.
        if let Err(error) = gpu.reserve_attention_pair()
            && error.kind() != io::ErrorKind::OutOfMemory
        {
            return Err(error);
        }

        Ok(ContextProjector {
            model: &self.model,
            matrices: std::array::from_fn(|stage| queries[stage][2].clone()),
            attention_pairs: 0,
            gpu,
            norm,
            hidden: vec![0.0; COMMIT_ROWS * DIM],
            committed: 0,
            capacity: context,
        })
    }
}

fn check_tensor(
    model: &Gguf,
    name: &str,
    dimensions: &[usize],
    kinds: &[TensorType],
) -> io::Result<()> {
    let Tensor {
        dimensions: shape,
        kind,
        ..
    } = model.tensor(name)?;
    if shape.len() != dimensions.len()
        || !shape
            .iter()
            .zip(dimensions)
            .all(|(&actual, &expected)| actual == expected as u64)
        || !kinds.contains(kind)
    {
        return Err(invalid(format!(
            "unsupported DSpark tensor {name}: {kind:?} {shape:?}"
        )));
    }
    Ok(())
}

struct ContextProjector<'a> {
    attention_pairs: u64,
    model: &'a Gguf,
    matrices: [String; STAGES],
    gpu: PackedMatvec,
    norm: Vec<f32>,
    hidden: Vec<f32>,
    committed: usize,
    capacity: usize,
}

impl ContextProjector<'_> {
    fn vector(&mut self, name: &str, width: usize) -> io::Result<Vec<f32>> {
        let mut values = vec![0.0; width];
        self.gpu.unpack_row(self.model, name, 0, &mut values)?;
        Ok(values)
    }
    /// Discard the previous sequence's draft context. Subsequent commits overwrite its rows.
    pub fn reset(&mut self) {
        self.committed = 0;
        self.attention_pairs = 0;
    }

    fn commit_block(&mut self, features: &[f32]) -> io::Result<()> {
        let width = STAGES * DIM;
        let tokens = features.len() / width;
        let start = self.committed;
        if !features.len().is_multiple_of(width)
            || tokens == 0
            || tokens > COMMIT_ROWS
            || tokens > self.capacity - start
        {
            return Err(invalid("invalid DSpark context block"));
        }
        let hidden = &mut self.hidden[..tokens * DIM];
        let native = self.model.tensor(CONTEXT_PROJECTION)?.kind == TensorType::Bf16;
        if native {
            self.gpu.enqueue_bf16_projection_batch(
                self.model,
                CONTEXT_PROJECTION,
                features,
                width,
                DIM,
            )?;
        } else {
            self.gpu.pack_dense_q8_rows(features)?;
            self.gpu
                .enqueue_shared_dense_q8(self.model, CONTEXT_PROJECTION, width, DIM, tokens)?;
        }
        self.gpu.download(hidden)?;
        for row in hidden.chunks_exact_mut(DIM) {
            apply_rms(&self.norm, row);
        }
        // Each stage uses the same normalized rows. Leave its KV projections on the GPU.
        if !native {
            self.gpu.pack_dense_q8_rows(hidden)?;
        }
        let mut phases = [Default::default(); COMMIT_ROWS];
        for (index, phase) in phases[..tokens].iter_mut().enumerate() {
            *phase =
                super::rotary_sin_cos(start + index, false, false).map(|(sin, cos)| [sin, cos]);
        }
        for (stage, matrix) in self.matrices.iter().enumerate() {
            if native {
                self.gpu
                    .enqueue_bf16_projection_batch(self.model, matrix, hidden, DIM, HEAD_DIM)?;
            } else {
                self.gpu
                    .enqueue_shared_dense_q8(self.model, matrix, DIM, HEAD_DIM, tokens)?;
            }
            self.gpu
                .commit_projected_attention_rows(stage, start, &phases[..tokens], NORM_EPS)?;
        }
        self.committed += tokens;
        Ok(())
    }

    /// Run one stage's dense attention on the pending token and four mask tokens.
    /// Inputs have already been collapsed and normalized by the stage's attention connection.
    /// The first stage can supply only the pending row and the common mask row.
    pub fn attend_stage(
        &mut self,
        stage: usize,
        input: &[f32],
        output: &mut [f32],
    ) -> io::Result<()> {
        let phases: [DeviceRotaryPhases; BLOCK] =
            std::array::from_fn(|i| RotaryPhases::new(self.committed + i, false).device_pairs());
        self.gpu
            .attend_block_on_device(stage, self.committed, &phases, input, output, NORM_EPS)?;
        self.attention_pairs +=
            (BLOCK / 2) as u64 * u64::from(self.gpu.attention_pair_bytes() != 0);
        Ok(())
    }
}

struct DraftMix {
    matrix: String,
    base: Vec<f32>,
    scale: Vec<f32>,
    norm: Vec<f32>,
}

impl DraftMix {
    fn load(
        context: &mut ContextProjector<'_>,
        stage: usize,
        part: &str,
        matrix: String,
    ) -> io::Result<Self> {
        let vector_name = |name| block(stage, &format!("hc_{part}_{name}.weight"));
        Ok(Self {
            matrix,
            base: context.vector(&vector_name("base"), MIX_SIZE)?,
            scale: context.vector(&vector_name("scale"), 3)?,
            norm: context.vector(&block(stage, &format!("{part}_norm.weight")), DIM)?,
        })
    }
}

// Keep all rows contiguous so the projection can consume the residuals directly.
struct DraftRows {
    streams: Vec<[f32; STREAMS * DIM]>,
    pre: [[f32; STREAMS]; BLOCK],
}

impl DraftRows {
    fn new() -> Self {
        Self {
            streams: vec![[0.0; STREAMS * DIM]; BLOCK],
            pre: [[0.0; STREAMS]; BLOCK],
        }
    }

    fn reset(&mut self, embedding: &[f32], mask: &[f32]) {
        for stream in self.streams[0].chunks_exact_mut(DIM) {
            stream.copy_from_slice(embedding);
        }
        for row in &mut self.streams[1..] {
            row.copy_from_slice(mask);
        }
        self.pre.fill([1.0, 0.0, 0.0, 0.0]);
    }

    fn update(&mut self, mixes: &[Mix], output: &[f32]) {
        for (i, mix) in mixes.iter().enumerate() {
            mix.expand(&output[i * DIM..(i + 1) * DIM], &mut self.streams[i]);
            self.pre[i] = mix.pre;
        }
    }

    fn collapse_into(&self, i: usize, output: &mut [f32]) {
        Mix::collapse_into(&self.streams[i], &self.pre[i], output);
    }
}

struct DraftStage {
    experts: LayerExperts,
    router: String,
    attention: DraftMix,
    feed_forward: DraftMix,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Candidate {
    pub token: u32,
    pub confidence: f32,
}

// SpecDec++ (https://arxiv.org/abs/2405.19715): only the cumulative
// stopping rule. Use DSpark scores as conditional acceptance estimates
// without a trained predictor. Target verification remains unchanged.
fn proposal_score(previous: f32, confidence: f32, cumulative: bool) -> f32 {
    if cumulative {
        previous * confidence
    } else {
        confidence
    }
}

#[test]
fn confidence_accumulates_only_within_a_proposal() {
    let first = proposal_score(1.0, 0.5, true);
    assert_eq!(first, 0.5);
    assert_eq!(proposal_score(first, 0.5, true), 0.25);
    assert_eq!(proposal_score(first, 0.5, false), 0.5);
}

pub struct Drafter<'a> {
    rows: DraftRows,
    heat: Option<Box<[[f32; EXPERTS]; STAGES]>>,
    pub(super) skipped_routes: u64,
    pub(super) output_pairs: u64,
    pub(super) host_markov_rows: u64,
    pub(super) skipped_context_rows: usize,
    context: ContextProjector<'a>,
    stages: Vec<DraftStage>,
    biases: Vec<f32>,
    head_norm: Vec<f32>,
    confidence: Vec<f32>,
    confidence_bias: f32,
    capture_layers: [usize; STAGES],
    mask_token: u32,
}

impl Drafter<'_> {
    pub(super) fn audit_experts(
        &mut self,
        sealed: bool,
    ) -> io::Result<std::sync::Arc<crate::gguf::RowAudit>> {
        if sealed && self.preloaded_experts() != STAGES * EXPERTS {
            return Err(invalid(
                "resident experts require all DSpark experts in the device cache",
            ));
        }
        if sealed {
            self.context.gpu.pin_preloaded_experts(EXPERTS)?;
        }
        self.context
            .model
            .audit_rows(super::expert_io::is_expert_weight, sealed)
    }

    pub(super) fn resident_expert_batch_bytes(&self) -> usize {
        self.context.gpu.resident_expert_batch_bytes()
    }

    pub(super) fn weight_bytes(&self) -> usize {
        self.context.gpu.resident_weight_bytes()
    }

    pub(super) fn preloaded_experts(&self) -> usize {
        self.context.gpu.preloaded_experts()
    }

    pub(super) fn expert_cache_bytes(&self) -> usize {
        self.context.gpu.routed_cache_bytes()
    }

    pub(super) fn host_expert_cache_bytes(&self) -> usize {
        self.context.gpu.host_expert_cache_bytes()
    }

    pub(super) fn enable_resident_only(&mut self) -> io::Result<()> {
        if !(0..STAGES).all(|stage| self.context.gpu.can_refresh(stage, EXPERTS)) {
            return Err(invalid(
                "resident-only DSpark requires VRAM slots and full draft host cache",
            ));
        }
        self.heat = Some(Box::new([[0.; EXPERTS]; STAGES]));
        Ok(())
    }
    pub(super) fn reserve_host_experts(
        &mut self,
        limit: usize,
        read_threads: Option<usize>,
        weight_copy_stream: bool,
    ) -> io::Result<()> {
        let gpu = &mut self.context.gpu;
        if let Some(threads) = read_threads {
            gpu.set_weight_read_threads(threads)?;
        }
        if weight_copy_stream {
            gpu.enable_weight_copy_stream()?;
        }
        let names = self
            .stages
            .iter()
            .map(|stage| stage.experts.routed.each_ref().map(String::as_str))
            .collect::<Vec<_>>();
        let counts = vec![vec![1; EXPERTS]; STAGES];
        gpu.load_host_experts(self.context.model, &names, &counts, limit, None, false)
    }

    pub(super) fn attention_pairs(&self) -> u64 {
        self.context.attention_pairs
    }

    pub(super) fn attention_pair_bytes(&self) -> usize {
        self.context.gpu.attention_pair_bytes()
    }

    pub fn reset(&mut self) {
        self.context.reset();
        self.output_pairs = 0;
        self.skipped_routes = 0;
        self.host_markov_rows = 0;
        self.skipped_context_rows = 0;
    }

    pub fn commit(&mut self, captured: &[f32]) -> io::Result<()> {
        if captured.len() != STAGES * DIM {
            return Err(invalid("wrong DSpark feature width"));
        }
        self.context.commit_block(captured)
    }

    /// Commit only the prefix the target retained after decoding or verification.
    pub fn commit_target(&mut self, target: &DeepSeek41<'_>) -> io::Result<()> {
        let capture = target
            .dspark_capture
            .as_ref()
            .filter(|capture| capture.layers == self.capture_layers)
            .ok_or_else(|| invalid("DSpark target capture must match the draft"))?;
        let end = target.history.len();
        if self.context.committed > end {
            return Err(invalid("DSpark target moved behind the committed prefix"));
        }
        let width = STAGES * DIM;
        // As the target advances, future draft queries cannot see rows before this window.
        // Keep absolute positions when committing rotary phases and writing GPU cache rows.
        let start = self
            .context
            .committed
            .max(end.saturating_sub(SLIDING_WINDOW));
        self.skipped_context_rows += start - self.context.committed;
        self.context.committed = start;
        while self.context.committed < end {
            let offset = self.context.committed % CAPTURE_ROWS;
            let count = (end - self.context.committed)
                .min(COMMIT_ROWS)
                .min(CAPTURE_ROWS - offset);
            self.context
                .commit_block(&capture.features[offset * width..(offset + count) * width])?;
        }
        Ok(())
    }

    /// Propose tokens using the target's embedding table and vocabulary projection.
    /// Only committed target context affects future calls.
    pub fn propose(
        &mut self,
        target: &mut DeepSeek41<'_>,
        pending: u32,
        count: usize,
        min_confidence: f32,
        cumulative: bool,
    ) -> io::Result<Vec<Candidate>> {
        if pending as usize >= VOCAB
            || !(1..=BLOCK).contains(&count)
            || !(0.0..=1.0).contains(&min_confidence)
        {
            return Err(invalid("invalid DSpark proposal input"));
        }
        let embedding = target.unpack("token_embd.weight", u64::from(pending), DIM)?;
        let fallback_mask;
        let mask = if let Some(capture) = target
            .dspark_capture
            .as_ref()
            .filter(|capture| capture.mask_token == self.mask_token)
        {
            &capture.mask_streams
        } else {
            fallback_mask = target
                .unpack("token_embd.weight", u64::from(self.mask_token), DIM)?
                .repeat(STREAMS);
            &fallback_mask
        };
        let rows = &mut self.rows;
        rows.reset(&embedding, mask);
        let mut input = vec![0.0; BLOCK * DIM];
        let mut attention = vec![0.0; BLOCK * DIM];
        for (stage, parameters) in self.stages.iter().enumerate() {
            let share_mask_projection = stage == 0 && self.context.gpu.attention_pair_bytes() != 0;
            let mix = if stage == 0 {
                // Before the first attention step, all mask rows have the
                // same residual and coefficients. Their positions diverge in attention.
                let (unique, repeated) = input.split_at_mut(2 * DIM);
                let mut mix =
                    prepare_rows::<2>(&parameters.attention, &mut self.context, rows, unique)?;
                if !share_mask_projection {
                    for values in repeated.chunks_exact_mut(DIM) {
                        values.copy_from_slice(&unique[DIM..]);
                    }
                }
                mix.resize(BLOCK, mix[1].clone());
                mix
            } else {
                prepare_rows::<BLOCK>(&parameters.attention, &mut self.context, rows, &mut input)?
            };
            let attention_input = if share_mask_projection {
                &input[..2 * DIM]
            } else {
                &input
            };
            self.context
                .attend_stage(stage, attention_input, &mut attention)?;
            rows.update(&mix, &attention);
            let mix = prepare_rows::<BLOCK>(
                &parameters.feed_forward,
                &mut self.context,
                rows,
                &mut input,
            )?;
            let bias = &self.biases[stage * EXPERTS..(stage + 1) * EXPERTS];
            let output = Self::run_moe(
                &mut self.context,
                self.heat.as_mut().map(|h| &mut h[stage]),
                &mut self.skipped_routes,
                stage,
                parameters,
                bias,
                &input,
            )?;
            rows.update(&mix, &output);
        }
        let mut previous = pending;
        let mut candidates = Vec::with_capacity(count);
        let mut score = 1.0;
        let mut markov = [0.0; MARKOV];
        let bf16_markov = self.context.model.tensor(MARKOV_INPUT)?.kind == TensorType::Bf16;
        let mut packed_markov = [0; MARKOV * size_of::<u16>()];
        let mut projected = 0..0;
        // Keep unnormalized rows for confidence when the output head runs ahead.
        let hidden = attention.as_chunks_mut::<DIM>().0;
        for index in 0..count {
            if !projected.contains(&index) {
                rows.collapse_into(index, &mut hidden[index]);
            }
            // Confidence already uses this Markov row on the host.
            self.context
                .model
                .read_rows(MARKOV_INPUT, u64::from(previous), &mut packed_markov)?;
            for (value, bytes) in markov.iter_mut().zip(packed_markov.as_chunks::<2>().0) {
                let bits = u16::from_le_bytes(*bytes);
                *value = if bf16_markov {
                    f32::from_bits(u32::from(bits) << 16)
                } else {
                    decode_f16(bits)
                };
            }
            self.host_markov_rows += 1;
            let confidence = sigmoid(
                hidden[index]
                    .iter()
                    .chain(&markov)
                    .zip(&self.confidence)
                    .map(|(x, w)| x * w)
                    .sum::<f32>()
                    + self.confidence_bias,
            );
            if !confidence.is_finite() {
                return Err(invalid("DSpark returned non-finite confidence"));
            }
            score = proposal_score(score, confidence, cumulative);
            if score < min_confidence {
                break;
            }
            // The target samples in descending probability order. Large draws
            // are less likely to choose the draft's greedy prediction. Use
            // confidence only to limit speculative work, never to accept a token.
            // Avoid changing window-dependent route pruning.
            #[cfg(feature = "cuda")]
            if target.disk_tail.is_none()
                && target.max_cold_share == 0.
                && target.tail_skip_w == 0.
                && target.ssd_tail_keep == 0
                && target.host_tail_keep == 0
                && target
                    .gpu
                    .unfiltered_draw(index)
                    .is_some_and(|u| u as f32 > confidence + 0.05)
            {
                break;
            }
            let base_row = if projected.contains(&index) {
                index - projected.start
            } else {
                let n = target.dspark_output_window.min(count - index).max(1);
                projected = index..index + n;
                let inputs = &mut input[..n * DIM];
                for (next, values) in projected.clone().zip(inputs.chunks_exact_mut(DIM)) {
                    if next != index {
                        rows.collapse_into(next, &mut hidden[next]);
                    }
                    values.copy_from_slice(&hidden[next]);
                    apply_rms(&self.head_norm, values);
                }
                #[cfg(feature = "cuda")]
                let compact = target.gpu.compact_draft(inputs, DIM, VOCAB)?;
                #[cfg(feature = "hip")]
                let compact = false;
                if compact {
                    self.output_pairs += (n / 2) as u64;
                } else if n >= 2 {
                    target.gpu.enqueue_resident_output_window(
                        target.model,
                        "output.weight",
                        inputs,
                        DIM,
                        VOCAB,
                    )?;
                    self.output_pairs += (n / 2) as u64;
                } else if !target.gpu.enqueue_rows_q8(
                    target.model,
                    "output.weight",
                    inputs,
                    VOCAB,
                )? {
                    target
                        .gpu
                        .enqueue_rows(target.model, "output.weight", 0, inputs, VOCAB)?;
                }
                0
            };
            self.context
                .gpu
                .enqueue_rows(self.context.model, MARKOV_OUTPUT, 0, &markov, VOCAB)?;
            // https://arxiv.org/abs/2408.07978 — shared Gumbel-Max sampling.
            // Preview the target's noise at this offset without advancing it.
            let preview = if target.gpu.shared_gumbel() {
                Some(
                    target
                        .gpu
                        .gumbel_pick(base_row, VOCAB, Some((&self.context.gpu, index)))?,
                )
            } else {
                None
            };
            previous = match preview {
                Some(id) => id,
                None => self
                    .context
                    .gpu
                    .greedy_output_row(Some((&target.gpu, base_row)), VOCAB)?,
            };
            candidates.push(Candidate {
                token: previous,
                confidence,
            });
        }
        Ok(candidates)
    }

    fn run_moe(
        context: &mut ContextProjector<'_>,
        mut heat: Option<&mut [f32; EXPERTS]>,
        skipped: &mut u64,
        stage: usize,
        parameters: &DraftStage,
        bias: &[f32],
        input: &[f32],
    ) -> io::Result<Vec<f32>> {
        let model = context.model;
        let gpu = &mut context.gpu;
        let mut entries = Vec::with_capacity(BLOCK * ROUTES);
        let mut misses = [false; EXPERTS];
        if let Some(h) = heat.as_deref_mut() {
            for score in h {
                *score *= 0.95;
            }
        }
        let mut output_scales = [1.0; BLOCK * ROUTES];
        let mut logits = [[0.0; EXPERTS]; BLOCK];
        let mut choices = [[RouterChoice::default(); TOP]; BLOCK];
        if !gpu.route_host_window(
            model,
            (&parameters.router, stage),
            input,
            &mut logits,
            &mut choices,
        )? {
            return Err(invalid("DSpark draft requires its FP32 GPU router"));
        }
        for (token, (mut choices, logits)) in choices.into_iter().zip(&logits).enumerate() {
            if choices[0].id == u32::MAX {
                choices = super::ranked_router_choices(logits, bias);
            }
            if choices
                .iter()
                .any(|choice| choice.id as usize >= EXPERTS || !choice.logit.is_finite())
            {
                return Err(invalid("DSpark returned an invalid expert"));
            }
            let scores = choices.map(|choice| {
                let id = choice.id as usize;
                if let Some(h) = heat.as_deref_mut() {
                    h[id] += 1.;
                    if !gpu.cached_route(stage, id) {
                        misses[id] = true;
                        *skipped += 1;
                        return 0.;
                    }
                }
                router_score(choice.logit)
            });
            let factor = 1.5 / scores.iter().sum::<f32>().max(1.0 / 16384.0);
            let slot = (token * ROUTES) as u32;
            entries.push((
                0,
                PrefillUse {
                    token: token as u32,
                    slot,
                    scale: 1.0,
                },
            ));
            for (rank, choice) in choices.iter().enumerate() {
                let output_slot = slot + rank as u32 + 1;
                output_scales[output_slot as usize] = scores[rank] * factor;
                if misses[choice.id as usize] {
                    continue;
                }
                entries.push((
                    choice.id as usize + 1,
                    PrefillUse {
                        token: token as u32,
                        slot: output_slot,
                        scale: 1.0,
                    },
                ));
            }
        }
        let (mut uses, experts) = expert_plan(&parameters.experts, entries);
        // Preserve physical slots. The unreferenced tail triggers zeroing in the reducer.
        uses.resize(BLOCK * ROUTES, uses[0]);
        let result = gpu.sum_prefill_experts(
            model,
            ExpertInputs::Routed(BLOCK),
            &uses,
            &experts,
            None,
            Some(&output_scales),
        )?;
        if let Some(h) = heat {
            let mut cold: Vec<_> = (0..EXPERTS).filter(|&i| misses[i]).collect();
            cold.sort_unstable_by(|&a, &b| h[b].total_cmp(&h[a]));
            for id in cold.into_iter().take(4) {
                gpu.refresh_route(stage, id)?;
            }
        }
        Ok(result)
    }
}

// Interleave independent sums so the CPU can issue multiple additions
// per cycle without changing the order of any one row's reduction.
fn row_norms<const N: usize, const W: usize>(rows: &[[f32; W]; N]) -> [f32; N] {
    let mut sums = [0.0; N];
    for i in 0..W {
        for (sum, row) in sums.iter_mut().zip(rows) {
            *sum += row[i] * row[i];
        }
    }
    sums.map(|sum| inverse_rms_from_sum(sum, W))
}

#[test]
fn draft_norms_match_individual_reductions() {
    fn check<const N: usize, const W: usize>() {
        let mut state = 1729u32;
        let rows: Vec<[f32; W]> = (0..N)
            .map(|row| {
                std::array::from_fn(|_| {
                    state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                    if row == 0 {
                        -0.0
                    } else {
                        state as i32 as f32 * 1e-9
                    }
                })
            })
            .collect();
        let norms = row_norms::<N, W>(rows.as_slice().try_into().unwrap());
        for (norm, row) in norms.iter().zip(rows.iter()) {
            assert_eq!(norm.to_bits(), super::inverse_rms(row).to_bits());
        }
    }
    check::<2, DIM>();
    check::<2, { STREAMS * DIM }>();
    check::<BLOCK, DIM>();
    check::<BLOCK, { STREAMS * DIM }>();
}

fn prepare_rows<const N: usize>(
    parameters: &DraftMix,
    context: &mut ContextProjector<'_>,
    rows: &DraftRows,
    input: &mut [f32],
) -> io::Result<Vec<Mix>> {
    let (input, []) = input.as_chunks_mut::<DIM>() else {
        return Err(invalid("incomplete DSpark row"));
    };
    let input: &mut [[f32; DIM]; N] = input
        .try_into()
        .map_err(|_| invalid("invalid DSpark row count"))?;
    let streams = rows.streams.first_chunk::<N>().expect("draft block fits");
    context.gpu.enqueue_bf16_projection_batch(
        context.model,
        &parameters.matrix,
        streams.as_flattened(),
        STREAMS * DIM,
        MIX_SIZE,
    )?;
    // Keep the host RMS reductions in the same order while the GPU projects all rows.
    for (i, values) in input.iter_mut().enumerate() {
        rows.collapse_into(i, values);
    }
    let norms = row_norms(streams);
    let scales = row_norms(input);
    for (values, scale) in input.iter_mut().zip(scales) {
        for (value, weight) in values.iter_mut().zip(&parameters.norm) {
            *value *= weight * scale;
        }
    }
    let mut scores = [[0.0; MIX_SIZE]; N];
    context.gpu.download(scores.as_flattened_mut())?;
    Ok(scores
        .iter()
        .zip(norms)
        .map(|(scores, norm)| Mix::from_scores(scores, norm, &parameters.scale, &parameters.base))
        .collect())
}

#[test]
fn draft_rows_keep_stream_order_across_updates_and_reset() {
    let mut rows = DraftRows::new();
    let values = |n| {
        (0..n)
            .map(|i| ((i * 71 % 257) as f32 - 128.0) / 73.0)
            .collect::<Vec<_>>()
    };
    let embedding = values(DIM);
    let mask = values(STREAMS * DIM);
    rows.reset(&embedding, &mask);
    let output = values(BLOCK * DIM);
    let mix = Mix::from_scores(
        &std::array::from_fn(|i| i as f32 / 21.0),
        0.75,
        &[1.0; 3],
        &[0.0; MIX_SIZE],
    );
    for _ in 0..2 {
        let old = rows.streams.clone();
        rows.update(&vec![mix.clone(); BLOCK], &output);
        for (i, src) in old.iter().enumerate() {
            assert_eq!(rows.pre[i], mix.pre);
            for (dst, stream) in rows.streams[i].chunks_exact(DIM).enumerate() {
                for (j, &value) in stream.iter().enumerate() {
                    let mut expected = output[i * DIM + j] * mix.post[dst];
                    for k in 0..STREAMS {
                        expected += mix.residual[k][dst] * src[k * DIM + j];
                    }
                    assert_eq!(expected.to_bits(), value.to_bits());
                }
            }
        }
    }
    rows.reset(&embedding, &mask);
    assert_eq!(rows.streams[0].as_slice(), embedding.repeat(STREAMS));
    assert!(rows.streams[1..].iter().all(|r| r.as_slice() == mask));
    assert_eq!(rows.pre, [[1.0, 0.0, 0.0, 0.0]; BLOCK]);
}
