use std::io;

use super::{
    DIM, DeepSeek41, ExpertMode, LAYERS, MIX_EPS, MIX_SIZE, NORM_EPS, Output, OutputHeadInput,
    TokenState, block, prefill::CompressionJournal,
};

// Exact Q8 projections reuse weights across this many prompt positions.
pub(super) const ORDERED_ROWS: usize = 32;

// Each remaining local attention layer can extend a dependency by
// at most 127 positions. Keep the DSpark capture plus a rollback window.
fn upper_cut(rows: usize, layer: usize) -> usize {
    let retain = (LAYERS - layer) * (super::SLIDING_WINDOW - 1) + 512;
    rows.saturating_sub(retain) / ORDERED_ROWS * ORDERED_ROWS
}

#[test]
fn shrinking_suffix_preserves_all_dependencies() {
    for original in [32, 512, 640, 1024, 2048, 2925, 7000, 8192] {
        let mut n = original;
        for layer in 21..LAYERS {
            let cut = upper_cut(n, layer);
            assert!(cut.is_multiple_of(ORDERED_ROWS));
            n -= cut;
            assert!(n >= original.min(512 + (LAYERS - layer) * 127));
            assert!(n < 512 + (LAYERS - layer) * 127 + ORDERED_ROWS);
        }
    }
}

impl DeepSeek41<'_> {
    pub(super) fn with_gpu_residual(mut self, rows: usize) -> io::Result<Self> {
        if !self.history.is_empty()
            || self.gpu.attention_cache_bytes() == 0
            || self.expert_mode == ExpertMode::Fp32
        {
            return Err(io::Error::other(
                "GPU residual requires reserved GPU attention and Q8 experts",
            ));
        }
        let mut names = Vec::with_capacity(2 * LAYERS);
        let mut parameters = Vec::with_capacity(2 * LAYERS * (DIM + MIX_SIZE + 3));
        for layer in 0..LAYERS {
            for sublayer in ["attn", "ffn"] {
                names.push(block(layer, &format!("hc_{sublayer}_fn.weight")));
                parameters
                    .extend(self.vector(&block(layer, &format!("{sublayer}_norm.weight")), DIM)?);
                parameters.extend(self.vector(
                    &block(layer, &format!("hc_{sublayer}_base.weight")),
                    MIX_SIZE,
                )?);
                parameters
                    .extend(self.vector(&block(layer, &format!("hc_{sublayer}_scale.weight")), 3)?);
            }
        }
        self.gpu
            .reserve_residual(self.model, DIM, rows, &names, &parameters)?;
        if let Some(edit) = &self.ablation {
            let (basis, rank) = edit.directions();
            self.gpu.reserve_residual_directions(basis, rank)?;
        }
        Ok(self)
    }

    pub(super) fn uses_gpu_residual(&self) -> bool {
        self.gpu.residual_rows() != 0 && self.expert_mode != ExpertMode::Fp32
    }

    pub(super) fn forward_residual(
        &mut self,
        token: u32,
        logits: bool,
    ) -> io::Result<Option<Vec<f32>>> {
        self.run_residual_window(&[token], None)?;
        if logits {
            self.token_logits(OutputHeadInput::Residual(0)).map(Some)
        } else {
            Ok(None)
        }
    }

    pub(super) fn run_residual_window(
        &mut self,
        tokens: &[u32],
        mut pending: Option<&mut CompressionJournal>,
    ) -> io::Result<Vec<TokenState>> {
        self.validate_tokens(tokens)?;
        if tokens.is_empty() || tokens.len() > self.gpu.residual_rows() {
            return Err(io::Error::other("invalid GPU residual window"));
        }
        let start = self.history.len();
        let mut states = Vec::with_capacity(tokens.len());
        for (row, &token) in tokens.iter().enumerate() {
            let state = self.start_token(token, start + row)?;
            self.gpu.start_residual(row, &state.streams, &state.pre)?;
            states.push(state);
        }
        self.history.extend_from_slice(tokens);
        let mut input = vec![0.0; DIM];
        let pair_width = 1 + usize::from(self.gpu.attention_pair_bytes() != 0);
        let verification = pending.is_some();
        let mut compression = Vec::with_capacity(states.len());
        for layer in 0..LAYERS {
            self.check_cancelled()?;
            if tokens.len() == 1 && self.engram.hints.is_some() {
                if layer == 0 {
                    self.hint_engram(0);
                } else if layer == self.engram.layers[0] as usize + 1 {
                    self.hint_engram(1);
                }
            }
            let part = 2 * layer;
            let strength = self
                .ablation
                .as_ref()
                .map_or(0.0, |edit| edit.strength(layer, Output::Attention));
            let module = self
                .engram
                .layers
                .iter()
                .position(|&value| value == layer as u64);
            let mut snapshots = pending
                .as_deref_mut()
                .map(|journal| &mut journal[layer])
                .filter(|rows| !rows.is_empty());
            let compressed = usize::from(self.ratios[layer] != 0);
            let source = self.sources[layer];
            // Prepare independent residuals together, then write attention rows in causal order.
            let batch = verification
                && self.fast_verify
                && self.gpu.supports_projection_batch(layer, states.len());
            if layer == 0 && batch {
                self.batch_verifications += 1;
            }
            let window = if batch { states.len() } else { pair_width };
            #[cfg(feature = "cuda")]
            let window = if verification {
                window
            } else {
                self.gpu
                    .projection_window(layer, states.len(), !verification)
                    .unwrap_or(window)
            };
            for (group, rows) in states.chunks_mut(window).enumerate() {
                let first = group * window;
                compression.clear();
                for (i, state) in rows.iter_mut().enumerate() {
                    let row = first + i;
                    if let Some(module) = module {
                        self.measure(
                            |p| &mut p.engram_ns,
                            |model| {
                                model.gpu.read_residual_streams(row, &mut state.streams)?;
                                model.apply_engram(
                                    layer,
                                    module,
                                    start + row,
                                    &mut state.streams,
                                )?;
                                model.gpu.write_residual_streams(row, &state.streams)
                            },
                        )?;
                    }
                }
                self.measure(
                    |p| &mut p.connections_and_norm_ns,
                    |model| {
                        model.gpu.prepare_residuals(
                            first..first + rows.len(),
                            part,
                            NORM_EPS,
                            MIX_EPS,
                        )
                    },
                )?;
                for row in first..first + rows.len() {
                    compression.push(self.measure(
                        |p| &mut p.attention_ns,
                        |model| {
                            if cfg!(feature = "hip") && (tokens.len() == 1 || verification) {
                                return model.prepare_compression_from(
                                    layer,
                                    start + row,
                                    super::ActivationRow::Residual(row),
                                );
                            }
                            if compressed != 0
                                && (source == layer
                                    || (start + row >= 512 && super::indexer::source(layer)))
                            {
                                model.gpu.read_residual_hidden(row, &mut input)?;
                            }
                            model.prepare_device_compression(layer, start + row, &input)
                        },
                    )?);
                    if let Some(snapshots) = &mut snapshots {
                        snapshots.push(self.attention[layer].pending.clone());
                    }
                }
                self.measure(
                    |p| &mut p.attention_ns,
                    |model| {
                        if batch || rows.len() > 2 {
                            let phases = rows
                                .iter()
                                .map(|row| row.phases[compressed].device_pairs())
                                .collect::<Vec<_>>();
                            let steps = compression
                                .iter()
                                .zip(&phases)
                                .enumerate()
                                .map(|(i, (state, (forward, inverse)))| {
                                    state.step(layer, start + first + i, forward, inverse)
                                })
                                .collect::<Vec<_>>();
                            return model
                                .gpu
                                .attend_residual_batch(&steps, first, part, NORM_EPS, strength);
                        }
                        let (left_forward, left_inverse) =
                            rows[0].phases[compressed].device_pairs();
                        let left =
                            compression[0].step(layer, start + first, &left_forward, &left_inverse);
                        if let Some(state) = rows.get(1) {
                            let (right_forward, right_inverse) =
                                state.phases[compressed].device_pairs();
                            let right = compression[1].step(
                                layer,
                                start + first + 1,
                                &right_forward,
                                &right_inverse,
                            );
                            model.gpu.attend_residual_pair(
                                first,
                                part,
                                [left, right],
                                NORM_EPS,
                                strength,
                            )
                        } else {
                            model
                                .gpu
                                .attend_residual(first, part, left, NORM_EPS, strength)
                        }
                    },
                )?;
            }
            self.measure(
                |p| &mut p.connections_and_norm_ns,
                |model| {
                    model
                        .gpu
                        .prepare_residuals(0..states.len(), part + 1, NORM_EPS, MIX_EPS)
                },
            )?;
            self.measure(
                |p| &mut p.moe_ns,
                |model| model.residual_moe(layer, states.len(), part + 1, verification),
            )?;
            if let Some(capture) = &mut self.dspark_capture {
                for row in 0..states.len() {
                    if let Some(output) = capture.row(layer, start + row) {
                        self.gpu.read_residual_mean(row, output)?;
                    }
                }
            }
        }
        Ok(states)
    }
}

impl DeepSeek41<'_> {
    fn ordered_coefficients(
        &mut self,
        layer: usize,
        part: usize,
        stats: &mut [[f32; 26]],
    ) -> io::Result<()> {
        use super::{Mix, STREAMS};
        let name = if part % 2 == 0 { "attn" } else { "ffn" };
        let base = self.vector(&block(layer, &format!("hc_{name}_base.weight")), MIX_SIZE)?;
        let scale = self.vector(&block(layer, &format!("hc_{name}_scale.weight")), 3)?;
        self.gpu.ordered_mix(part, stats, |stats| {
            for row in stats {
                let inv = |sum: f32, n: usize| (sum / n as f32 + NORM_EPS).sqrt().recip();
                let mix = Mix::from_scores(
                    row[..MIX_SIZE].try_into().unwrap(),
                    inv(row[24], STREAMS * DIM),
                    &scale,
                    &base,
                );
                row[..4].copy_from_slice(&mix.pre);
                row[4..8].copy_from_slice(&mix.post);
                row[8..24].copy_from_slice(mix.residual.as_flattened());
                row[25] = inv(row[25], DIM);
            }
        })
    }

    fn wide_engram(
        &mut self,
        layer: usize,
        module: usize,
        start: usize,
        n: usize,
        inputs: &mut [f32],
    ) -> io::Result<()> {
        use super::{STREAMS, TensorType};
        use rayon::prelude::*;
        use std::collections::HashMap;
        const WIDTH: usize = STREAMS * DIM;
        const PROJECTED: usize = WIDTH + DIM;
        let name = block(layer, "engram_kv.weight");
        let batched = self.q8_engram
            && n >= 128
            && matches!(
                self.model.tensor(&name)?.kind,
                TensorType::Q6K | TensorType::Q8_0
            );
        let batch = (inputs.len() / WIDTH).min(if batched { 256 } else { 32 });
        let mut projections = Vec::new();
        for first in (0..n).step_by(batch) {
            self.check_cancelled()?;
            let count = batch.min(n - first);
            let rows = &mut inputs[..count * WIDTH];
            self.gpu.read_residual_streams(first, rows)?;
            if batched {
                // Repeated n-grams share only the table projection. Every
                // position still evaluates its own residual-dependent gate.
                let mut slots = HashMap::with_capacity(count);
                let mut keys = Vec::with_capacity(count);
                let mut indices = Vec::with_capacity(count);
                for position in start + first..start + first + count {
                    let key = self.engram.rows(module, &self.history[..=position]);
                    indices.push(*slots.entry(key).or_insert_with(|| {
                        keys.push(key);
                        keys.len() - 1
                    }));
                }
                if let Some(profile) = &mut self.profile {
                    profile.engram_projection_cache_hits += (count - keys.len()) as u64;
                    profile.engram_q8_1 += keys.len() as u64;
                }
                // Pad only the final wave group. The extra results are never selected.
                keys.resize(keys.len().next_multiple_of(8), keys[0]);
                projections.resize(keys.len() * PROJECTED, 0.);
                for (keys, dst) in keys
                    .chunks(ORDERED_ROWS)
                    .zip(projections.chunks_mut(ORDERED_ROWS * PROJECTED))
                {
                    self.gpu.project_gathered_batch(
                        self.model,
                        "per_layer_token_embd.weight",
                        keys,
                        &name,
                        dst,
                    )?;
                }
                let weights = &self.engram.gate_weights[module];
                let gate = |(stream, index): (&mut [f32], usize)| {
                    let offset = index * PROJECTED;
                    Self::engram_gate(stream, &projections[offset..offset + PROJECTED], weights);
                };
                if let Some(pool) = self.gpu.cpu_workers() {
                    pool.install(|| rows.par_chunks_exact_mut(WIDTH).zip(indices).for_each(gate));
                } else {
                    rows.chunks_exact_mut(WIDTH).zip(indices).for_each(gate);
                }
            } else {
                for (i, streams) in rows.chunks_exact_mut(WIDTH).enumerate() {
                    self.apply_engram(layer, module, start + first + i, streams)?;
                }
            }
            self.gpu.write_residual_streams(first, rows)?;
        }
        Ok(())
    }

    /// Wide prefill keeps four streams per position on device. Preserve the
    /// host path's ordered RMS, coefficients, and final output head.
    pub(super) fn ordered_prefill(
        &mut self,
        mut start: usize,
        tokens: &[u32],
    ) -> io::Result<TokenState> {
        use super::{RotaryPhases, STREAMS};
        let mut n = tokens.len();
        let mut stats = vec![[0.; 26]; n];
        // Only Engram needs host scratch, for at most 256 four-stream rows.
        let mut engram = vec![0.; DIM * n.min(STREAMS * 256)];
        let mut rotations = Vec::with_capacity(n);
        if cfg!(feature = "hip") && self.images.is_empty() {
            if self.context > 512 && !self.gpu.has_fp16_kv() {
                return Err(io::Error::other("long contexts require FP16 GPU attention"));
            }
            #[cfg(feature = "hip")]
            self.measure(
                |p| &mut p.embedding_ns,
                |model| {
                    model
                        .gpu
                        .start_embedding_batch(model.model, "token_embd.weight", tokens)
                },
            )?;
            self.measure(
                |p| &mut p.attention_ns,
                |_| {
                    rotations.extend(
                        (start..start + n).map(|pos| {
                            [RotaryPhases::new(pos, false), RotaryPhases::new(pos, true)]
                        }),
                    );
                },
            );
        } else {
            for (row, &token) in tokens.iter().enumerate() {
                let state = self.start_token(token, start + row)?;
                self.gpu.start_residual(row, &state.streams, &state.pre)?;
                rotations.push(state.phases);
            }
        }
        // Layer 20 supplies all upper compressed KV and index keys.
        // Upper queries still select from the complete bank at each layer.
        const FIRST: usize = 21;
        let trim = self.prompt_skip
            && self.images.is_empty()
            && self.index.is_some()
            && (FIRST..LAYERS).all(|l| self.ratios[l] == 1 && self.sources[l] == FIRST - 1);
        let mut cleared = false;
        for layer in 0..LAYERS {
            if trim && layer >= FIRST {
                let cut = upper_cut(n, layer);
                if cut > 0 {
                    self.gpu.retain_residual_suffix(cut, n)?;
                    if !cleared {
                        self.gpu.clear_local_suffix(layer)?;
                        cleared = true;
                    }
                    stats.drain(..cut);
                    rotations.drain(..cut);
                    start += cut;
                    n -= cut;
                    self.upper_rows_skipped += cut;
                }
            }
            self.check_cancelled()?;
            if let Some(module) = self.engram.layers.iter().position(|&l| l == layer as u64) {
                self.measure(
                    |p| &mut p.engram_ns,
                    |model| model.wide_engram(layer, module, start, n, &mut engram),
                )?;
            }
            let part = 2 * layer;
            self.measure(
                |p| &mut p.connections_and_norm_ns,
                |m| m.ordered_coefficients(layer, part, &mut stats),
            )?;
            self.measure(
                |p| &mut p.attention_ns,
                |model| {
                    let compressed = usize::from(model.ratios[layer] != 0);
                    let strength = model
                        .ablation
                        .as_ref()
                        .map_or(0., |e| e.strength(layer, Output::Attention));
                    for (group, rows) in rotations.chunks(ORDERED_ROWS).enumerate() {
                        let first = group * ORDERED_ROWS;
                        let phases = rows
                            .iter()
                            .map(|r| r[compressed].device_pairs())
                            .collect::<Vec<_>>();
                        let compression = model.wide_compression(
                            layer,
                            start + first,
                            first..first + rows.len(),
                        )?;
                        let steps = compression
                            .iter()
                            .zip(&phases)
                            .enumerate()
                            .map(|(i, (state, (forward, inverse)))| {
                                state.step(layer, start + first + i, forward, inverse)
                            })
                            .collect::<Vec<_>>();
                        model
                            .gpu
                            .attend_ordered_batch(first, &steps, part, NORM_EPS, strength)?;
                    }
                    Ok::<_, io::Error>(())
                },
            )?;
            self.measure(
                |p| &mut p.connections_and_norm_ns,
                |m| m.ordered_coefficients(layer, part + 1, &mut stats),
            )?;
            self.measure(
                |p| &mut p.moe_ns,
                |m| m.residual_moe(layer, n, part + 1, false),
            )?;
            if let Some(capture) = &mut self.dspark_capture {
                for row in n.saturating_sub(super::dspark::CAPTURE_ROWS)..n {
                    if let Some(dst) = capture.row(layer, start + row) {
                        self.gpu.read_residual_mean(row, dst)?;
                    }
                }
            }
        }
        let mut last = TokenState {
            streams: vec![0.; STREAMS * DIM],
            pre: [0.; STREAMS],
            phases: rotations.pop().expect("nonempty prefill"),
        };
        last.pre.copy_from_slice(&stats[n - 1][..STREAMS]);
        self.gpu.read_residual_streams(n - 1, &mut last.streams)?;
        Ok(last)
    }
}
