use std::io;

use super::{
    DIM, DeepSeek41, ExpertMode, LAYERS, MIX_EPS, MIX_SIZE, NORM_EPS, Output, OutputHeadInput,
    TokenState, block, prefill::CompressionJournal,
};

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
            let window = pair_width;
            #[cfg(feature = "cuda")]
            let window = if !verification && self.gpu.supports_projection_batch(layer, states.len())
            {
                states.len()
            } else {
                window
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
                    self.measure(
                        |p| &mut p.connections_and_norm_ns,
                        |model| model.gpu.prepare_residual(row, part, NORM_EPS, MIX_EPS),
                    )?;
                    compression.push(self.measure(
                        |p| &mut p.attention_ns,
                        |model| {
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
                        #[cfg(feature = "cuda")]
                        if window > 2 {
                            let phases = rows
                                .iter()
                                .map(|row| row.phases[compressed].device_pairs())
                                .collect::<Vec<_>>();
                            let steps = compression
                                .iter()
                                .zip(&phases)
                                .enumerate()
                                .map(|(i, (state, (forward, inverse)))| {
                                    state.step(layer, start + i, forward, inverse)
                                })
                                .collect::<Vec<_>>();
                            return model
                                .gpu
                                .attend_residual_batch(&steps, part, NORM_EPS, strength);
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

#[cfg(feature = "hip")]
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

    /// Wide prefill keeps four streams per position on device. Preserve the
    /// host path's ordered RMS, coefficients, and final output head.
    pub(super) fn ordered_prefill(
        &mut self,
        start: usize,
        states: &mut [TokenState],
    ) -> io::Result<()> {
        let n = states.len();
        let mut stats = vec![[0.; 26]; n];
        let mut inputs = vec![0.; DIM * n];
        for (row, state) in states.iter().enumerate() {
            self.gpu.start_residual(row, &state.streams, &state.pre)?;
        }
        for layer in 0..LAYERS {
            self.check_cancelled()?;
            if let Some(module) = self.engram.layers.iter().position(|&l| l == layer as u64) {
                self.measure(
                    |p| &mut p.engram_ns,
                    |model| {
                        // Reuse the idle projection buffer for contiguous DMA.
                        // Apply the host projections in the original token order.
                        let width = super::STREAMS * DIM;
                        let batch = (inputs.len() / width).min(32);
                        for first in (0..n).step_by(batch) {
                            let rows = &mut inputs[..batch.min(n - first) * width];
                            model.gpu.read_residual_streams(first, rows)?;
                            for (i, streams) in rows.chunks_exact_mut(width).enumerate() {
                                model.apply_engram(layer, module, start + first + i, streams)?;
                            }
                            model.gpu.write_residual_streams(first, rows)?;
                        }
                        Ok::<_, io::Error>(())
                    },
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
                    if compressed != 0
                        && (model.sources[layer] == layer || super::indexer::source(layer))
                    {
                        model.gpu.read_residual_hidden(0, &mut inputs)?;
                    }
                    let strength = model
                        .ablation
                        .as_ref()
                        .map_or(0., |e| e.strength(layer, Output::Attention));
                    for (group, rows) in states.chunks(32).enumerate() {
                        let first = group * 32;
                        let phases = rows
                            .iter()
                            .map(|r| r.phases[compressed].device_pairs())
                            .collect::<Vec<_>>();
                        let compression = model.wide_compression(
                            layer,
                            start + first,
                            &inputs[first * DIM..(first + rows.len()) * DIM],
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
        let last = &mut states[n - 1];
        last.pre.copy_from_slice(&stats[n - 1][..4]);
        self.gpu.read_residual_streams(n - 1, &mut last.streams)
    }
}
