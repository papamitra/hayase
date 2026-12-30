use std::io;

use super::{
    DIM, DeepSeek41, ExpertMode, LAYERS, MIX_EPS, MIX_SIZE, NORM_EPS, Output, OutputHeadInput,
    RotaryPhases, TokenState, block, prefill::CompressionJournal,
};

// Keep compression, upper-layer cuts and the final partial tile aligned.
pub(super) const ORDERED_ROWS: usize = 32;
pub(super) const ENGRAM_BATCH: usize = 256;
#[cfg(feature = "hip")]
pub(super) const PROJECTION_WINDOWS: [usize; 3] = [512, 128, ORDERED_ROWS];

// Appending a partial tile can switch a complete WMMA projection to
// the scalar path. Keep that tail in a separate launch.
fn projection_ranges(rows: usize, window: usize) -> impl Iterator<Item = std::ops::Range<usize>> {
    let full = rows / ORDERED_ROWS * ORDERED_ROWS;
    (0..full)
        .step_by(window)
        .map(move |first| first..(first + window).min(full))
        .chain((full < rows).then_some(full..rows))
}

// A 32-query tile already needs 32 MiB at 256K. Use the same bounded
// score workspace for wider projections at shorter context lengths.
fn index_tile(rows: usize, end: usize, capacity: usize) -> usize {
    // Keep the indexer's batching independent of the wider dense projections.
    let rows = rows.min(128);
    if rows <= capacity && rows * end <= 8 * 1024 * 1024 {
        rows
    } else {
        ORDERED_ROWS
    }
}

#[test]
fn index_tiles_keep_partial_groups_and_bound_score_storage() {
    assert_eq!(index_tile(512, 65536, 512), 128);
    assert_eq!(index_tile(512, 65537, 512), 32);
    assert_eq!(index_tile(128, 16384, 128), 128);
    assert_eq!(index_tile(128, 65536, 128), 128);
    assert_eq!(index_tile(128, 65537, 128), 32);
    assert_eq!(index_tile(128, 7000, 64), 32);
    assert_eq!(index_tile(64, 32768, 64), 64);
    assert_eq!(index_tile(32, 262144, 128), 32);
    for start in [0, 1, 512, 1023, 16384, 65536] {
        for n in [1, 31, 32, 33, 127, 128, 129, 7001, 8192, 16384] {
            let mut next = 0;
            for range in projection_ranges(n, 512) {
                let tile = index_tile(range.len(), start + range.end, 128);
                for base in range.clone().step_by(tile) {
                    let end = range.end.min(base + tile);
                    assert_eq!(next, base);
                    assert!(end == n || (end - base).is_multiple_of(ORDERED_ROWS));
                    next = end;
                }
            }
            assert_eq!(next, n);
        }
    }
}

#[test]
fn wider_projections_keep_the_same_fallback_tiles() {
    for n in [
        1, 16, 31, 32, 33, 63, 96, 127, 128, 129, 7000, 7001, 8192, 16384,
    ] {
        let original = projection_ranges(n, ORDERED_ROWS).collect::<Vec<_>>();
        for window in [128, 512, 1024] {
            let mut tiles = Vec::new();
            for range in projection_ranges(n, window) {
                assert!(range.len() <= window);
                assert!(range.len().is_multiple_of(ORDERED_ROWS) || range.len() < ORDERED_ROWS);
                for first in range.clone().step_by(ORDERED_ROWS) {
                    tiles.push(first..(first + ORDERED_ROWS).min(range.end));
                }
            }
            assert_eq!(tiles, original);
        }
    }
}

// Layer 20 builds the shared compressed KV and index keys.
const FIRST_SHARED: usize = 21;

pub(super) fn resets_upper(rows: usize) -> bool {
    upper_cut(rows, FIRST_SHARED) > 0
}

// Each remaining local attention layer can extend a dependency by
// at most 127 positions. Keep the DSpark capture plus a rollback window.
fn upper_cut(rows: usize, layer: usize) -> usize {
    let retain = (LAYERS - layer) * (super::SLIDING_WINDOW - 1) + 512;
    rows.saturating_sub(retain) / ORDERED_ROWS * ORDERED_ROWS
}

#[test]
fn interior_skip_needs_a_fresh_upper_window() {
    let keep = (LAYERS - FIRST_SHARED) * (super::SLIDING_WINDOW - 1) + 512;
    assert!(!resets_upper(0));
    assert!(!resets_upper(keep + ORDERED_ROWS - 1));
    assert!(resets_upper(keep + ORDERED_ROWS));
    assert!(resets_upper(16384));
}

#[test]
fn shrinking_suffix_preserves_all_dependencies() {
    for original in [32, 512, 640, 1024, 2048, 2925, 7000, 8192, 16384] {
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

    pub(super) fn supports_verification_batch(&self, layer: usize, rows: usize) -> bool {
        // Extra HIP projection scratch is for ordered prompts only.
        (!cfg!(feature = "hip") || rows <= ORDERED_ROWS)
            && self.gpu.supports_projection_batch(layer, rows)
    }

    // The GPU retains residuals through the output head. Only the rotary
    // phases need to remain on the host during verification.
    fn start_residual_rows(
        &mut self,
        start: usize,
        tokens: &[u32],
    ) -> io::Result<Vec<[RotaryPhases; 2]>> {
        let n = tokens.len();
        let mut rotations = Vec::with_capacity(n);
        if self.images.is_empty() {
            if self.context > 512 && !self.gpu.has_fp16_kv() {
                return Err(io::Error::other("long contexts require FP16 GPU attention"));
            }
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
        Ok(rotations)
    }

    pub(super) fn run_residual_window(
        &mut self,
        tokens: &[u32],
        mut pending: Option<&mut CompressionJournal>,
    ) -> io::Result<()> {
        self.validate_tokens(tokens)?;
        if tokens.is_empty() || tokens.len() > self.gpu.residual_rows() {
            return Err(io::Error::other("invalid GPU residual window"));
        }
        let start = self.history.len();
        let rotations = self.start_residual_rows(start, tokens)?;
        self.history.extend_from_slice(tokens);
        let scratch_rows = tokens
            .len()
            .min(super::dspark::CAPTURE_ROWS)
            .max(super::STREAMS * tokens.len().min(32));
        let mut input = vec![0.0; DIM * scratch_rows];
        let pair_width = 1 + usize::from(self.gpu.attention_pair_bytes() != 0);
        let verification = pending.is_some();
        let mut compression = Vec::with_capacity(tokens.len());
        for layer in 0..LAYERS {
            self.check_cancelled()?;
            if layer == 0 {
                self.prepare_engram(0, start, tokens.len())?;
            } else if layer == self.engram.layers[0] as usize + 1 {
                self.prepare_engram(1, start, tokens.len())?;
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
                && self.supports_verification_batch(layer, tokens.len());
            if layer == 0 && batch {
                self.batch_verifications += 1;
            }
            let window = if batch { tokens.len() } else { pair_width };
            #[cfg(feature = "cuda")]
            let window = if verification {
                window
            } else {
                self.gpu
                    .projection_window(layer, tokens.len(), !verification)
                    .unwrap_or(window)
            };
            if let Some(module) = module {
                self.measure(
                    |p| &mut p.engram_ns,
                    |model| {
                        model.wide_engram(layer, module, start, tokens.len(), &mut input, false)
                    },
                )?;
            }
            for (group, rows) in rotations.chunks(window).enumerate() {
                let first = group * window;
                compression.clear();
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
                // A single residual row may complete a pair left by verification.
                // It needs the same journal logic but no persistent rollback list.
                let single = tokens.len() == 1 && self.gpu.has_device_selection();
                let mut single_journal = Vec::new();
                if ((batch && rows.len() > 1) || single)
                    && (self.ratios[layer] == 1
                        || ((snapshots.is_some() || single)
                            && self.attention[layer].pending.is_some()
                                == ((start + first) % 2 == 1)))
                    && super::indexer::source(layer)
                    && self.prefill_capacity() > super::CONTEXT
                    && self.index.is_some()
                {
                    compression = self.measure(
                        |p| &mut p.attention_ns,
                        |model| {
                            model.wide_compression(
                                layer,
                                start + first,
                                first..first + rows.len(),
                                |i| &rows[i][1].forward,
                                snapshots
                                    .as_deref_mut()
                                    .or_else(|| single.then_some(&mut single_journal)),
                                false,
                            )
                        },
                    )?;
                } else {
                    for row in first..first + rows.len() {
                        compression.push(self.measure(
                            |p| &mut p.attention_ns,
                            |model| {
                                if tokens.len() == 1 || verification {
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
                                    model.gpu.read_residual_hidden(row, &mut input[..DIM])?;
                                }
                                model.prepare_device_compression(layer, start + row, &input[..DIM])
                            },
                        )?);
                        if let Some(snapshots) = &mut snapshots {
                            snapshots.push(self.attention[layer].pending.clone());
                        }
                    }
                }
                self.measure(
                    |p| &mut p.attention_ns,
                    |model| {
                        if batch || rows.len() > 2 {
                            let phases = rows
                                .iter()
                                .map(|row| row[compressed].device_pairs())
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
                        let (left_forward, left_inverse) = rows[0][compressed].device_pairs();
                        let left =
                            compression[0].step(layer, start + first, &left_forward, &left_inverse);
                        if let Some(state) = rows.get(1) {
                            let (right_forward, right_inverse) = state[compressed].device_pairs();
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
                        .prepare_residuals(0..tokens.len(), part + 1, NORM_EPS, MIX_EPS)
                },
            )?;
            self.measure(
                |p| &mut p.moe_ns,
                |model| model.residual_moe(layer, tokens.len(), part + 1, verification),
            )?;
            if let Some(capture) = &mut self.dspark_capture {
                capture.capture_batch(&mut self.gpu, layer, start, tokens.len(), &mut input)?;
            }
        }
        Ok(())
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
        allow_q8_batch: bool,
    ) -> io::Result<()> {
        use super::STREAMS;
        use rayon::prelude::*;
        use std::collections::HashMap;
        const WIDTH: usize = STREAMS * DIM;
        const PROJECTED: usize = WIDTH + DIM;
        let name = block(layer, "engram_kv.weight");
        // Share the projection weights across a short verification window.
        // If any position already has a projection, the scalar path can reuse
        // it and consume just the misses queued by prepare_engram.
        #[cfg(feature = "cuda")]
        let short = self.q8_engram
            && (2..=crate::packed_gpu::MAX_OUTPUT_WINDOW).contains(&n)
            && self.gpu.supports_projection_batch(layer, n)
            && !self.engram.projections.get(module).is_some_and(|slots| {
                (start..start + n).any(|pos| {
                    let key = self.engram.rows(module, &self.history[..=pos]);
                    slots[super::Engram::slot(&key, slots.len())]
                        .as_ref()
                        .is_some_and(|e| e.round_input && e.rows == key)
                })
            });
        #[cfg(feature = "hip")]
        let short = false;
        let batched = self.q8_engram
            && (short || allow_q8_batch && n >= 128)
            && crate::packed_gpu::PackedMatvec::supports_engram_batch(
                self.model.tensor(&name)?.kind,
            );
        let batch = (inputs.len() / WIDTH).min(if batched { ENGRAM_BATCH } else { 32 });
        let window = ORDERED_ROWS;
        #[cfg(feature = "cuda")]
        let window = if batched
            && !short
            && self.gpu.can_project_engram(
                self.model.tensor(&name)?.kind,
                PROJECTED,
                super::ENGRAM_WIDTH * super::ENGRAM_ROWS,
                ENGRAM_BATCH,
            ) {
            ENGRAM_BATCH
        } else {
            window
        };
        #[cfg(feature = "hip")]
        let window =
            if batched && self.gpu.wmma_dense && self.gpu.supports_projection_batch(layer, 128) {
                128
            } else {
                window
            };
        #[cfg(feature = "hip")]
        let hot = {
            use super::engram_batch;
            let mut hot = HashMap::new();
            if window == 128 && n >= engram_batch::MIN_ROWS && !self.engram.batch_values.is_empty()
            {
                let keys = engram_batch::frequent(
                    (start..start + n).map(|pos| self.engram.rows(module, &self.history[..=pos])),
                    self.engram.batch_values.len() / PROJECTED,
                );
                for range in projection_ranges(keys.len(), window) {
                    self.check_cancelled()?;
                    self.gpu.project_gathered_batch(
                        self.model,
                        "per_layer_token_embd.weight",
                        &keys[range.clone()],
                        &name,
                        &mut self.engram.batch_values
                            [range.start * PROJECTED..range.end * PROJECTED],
                    )?;
                }
                if let Some(profile) = &mut self.profile {
                    profile.engram_q8_1 += keys.len() as u64;
                }
                hot.extend(keys.into_iter().enumerate().map(|(slot, key)| (key, slot)));
            }
            hot
        };
        let mut projections = Vec::new();
        for first in (0..n).step_by(batch) {
            self.check_cancelled()?;
            let count = batch.min(n - first);
            let rows = &mut inputs[..count * WIDTH];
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
                let unique = keys.len();
                #[cfg(feature = "hip")]
                let hits = if hot.is_empty() {
                    0
                } else {
                    super::engram_batch::compact(&mut keys, &mut indices, &hot)
                };
                #[cfg(feature = "cuda")]
                let hits = 0;
                if let Some(profile) = &mut self.profile {
                    profile.engram_projection_cache_hits += (count - unique + hits) as u64;
                    profile.engram_q8_1 += (unique - hits) as u64;
                }
                if hits == 0 && !short {
                    keys.resize(keys.len().next_multiple_of(8), keys[0]);
                }
                #[cfg(feature = "cuda")]
                if window == ENGRAM_BATCH && keys.len() > ORDERED_ROWS {
                    self.gpu.apply_gathered_engram(
                        self.model,
                        &name,
                        &keys,
                        &self.engram.gate_weights[module],
                        first..first + count,
                        &indices,
                        NORM_EPS,
                    )?;
                    continue;
                }
                self.gpu.read_residual_streams(first, rows)?;
                projections.resize(keys.len() * PROJECTED, 0.);
                // The 8/24-row tails stay on their original kernel.
                // Complete tiles can share more weight decodes.
                for range in projection_ranges(keys.len(), window) {
                    let dst = &mut projections[range.start * PROJECTED..range.end * PROJECTED];
                    self.gpu.project_gathered_batch(
                        self.model,
                        "per_layer_token_embd.weight",
                        &keys[range],
                        &name,
                        dst,
                    )?;
                }
                #[cfg(feature = "cuda")]
                if short && let Some(slots) = self.engram.projections.get_mut(module) {
                    for (key, values) in keys.iter().zip(projections.chunks_exact(PROJECTED)) {
                        let i = super::Engram::slot(key, slots.len());
                        let mut saved = slots[i].take().map_or_else(Vec::new, |e| e.values);
                        saved.clear();
                        saved.extend_from_slice(values);
                        slots[i] = Some(super::EngramProjection {
                            rows: *key,
                            round_input: true,
                            values: saved,
                        });
                    }
                }
                let weights = &self.engram.gate_weights[module];
                let gate = |(stream, index): (&mut [f32], usize)| {
                    #[cfg(feature = "hip")]
                    let (projections, index) = if index >= ENGRAM_BATCH {
                        (&self.engram.batch_values, index - ENGRAM_BATCH)
                    } else {
                        (&projections, index)
                    };
                    let offset = index * PROJECTED;
                    Self::engram_gate(stream, &projections[offset..offset + PROJECTED], weights);
                };
                if let Some(pool) = self.gpu.cpu_workers() {
                    pool.install(|| rows.par_chunks_exact_mut(WIDTH).zip(indices).for_each(gate));
                } else {
                    rows.chunks_exact_mut(WIDTH).zip(indices).for_each(gate);
                }
            } else {
                self.gpu.read_residual_streams(first, rows)?;
                for (i, streams) in rows.chunks_exact_mut(WIDTH).enumerate() {
                    self.apply_engram(layer, module, start + first + i, streams)?;
                }
            }
            self.gpu.write_residual_streams(first, rows)?;
        }
        Ok(())
    }

    pub(super) fn trims_upper(&self) -> bool {
        self.prompt_skip
            && self.images.is_empty()
            && self.index.is_some()
            && (FIRST_SHARED - 1..LAYERS)
                .all(|l| self.ratios[l] == 1 && self.sources[l] == FIRST_SHARED - 1)
    }

    /// Wide prefill keeps four streams per position on device. Preserve the
    /// host path's ordered RMS, coefficients, and final output head.
    pub(super) fn ordered_prefill(
        &mut self,
        mut start: usize,
        tokens: &[u32],
        interior: bool,
    ) -> io::Result<Option<TokenState>> {
        use super::STREAMS;
        let mut n = tokens.len();
        let mut stats = vec![[0.; 26]; n];
        // Only Engram needs host scratch, for at most 256 four-stream rows.
        let mut engram = vec![0.; DIM * n.min(STREAMS * ENGRAM_BATCH)];
        let mut rotations = self.start_residual_rows(start, tokens)?;
        let trim = self.trims_upper();
        debug_assert!(!interior || trim);
        // An interior chunk ends before layer 20 MoE. Rebuild the affected
        // expert working set only when this batch also replaces the upper KV.
        if self.rebuild_upper_cache && !interior && trim && start > 0 && resets_upper(n) {
            self.gpu.reset_routed_suffix(FIRST_SHARED - 1);
        }
        let mut cleared = false;
        for layer in 0..LAYERS {
            if trim && layer >= FIRST_SHARED {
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
            if n >= super::prefill::LOOKAHEAD_MIN && self.lookahead.is_some() {
                self.predict_layer_reads(layer, n)?;
            }
            if let Some(module) = self.engram.layers.iter().position(|&l| l == layer as u64) {
                self.measure(
                    |p| &mut p.engram_ns,
                    |model| model.wide_engram(layer, module, start, n, &mut engram, true),
                )?;
            }
            let kv_only = interior && layer + 1 == FIRST_SHARED;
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
                    let window = ORDERED_ROWS;
                    #[cfg(feature = "cuda")]
                    let window = if model.gpu.k_tensor_prefill {
                        [1024, 512]
                            .into_iter()
                            .find(|&size| model.gpu.supports_projection_batch(layer, size))
                            .unwrap_or(window)
                    } else {
                        window
                    };
                    #[cfg(feature = "hip")]
                    let window = if model.gpu.wmma_dense {
                        PROJECTION_WINDOWS
                            .into_iter()
                            .find(|&size| model.gpu.supports_projection_batch(layer, size))
                            .unwrap_or(window)
                    } else {
                        window
                    };
                    for range in projection_ranges(n, window) {
                        let (first, end) = (range.start, range.end);
                        let rows = &rotations[first..end];
                        let phases = rows
                            .iter()
                            .map(|r| r[compressed].device_pairs())
                            .collect::<Vec<_>>();
                        let tile =
                            index_tile(rows.len(), start + end, model.gpu.prefill_capacity());
                        let mut compression = Vec::with_capacity(rows.len());
                        for base in (first..end).step_by(tile) {
                            let limit = end.min(base + tile);
                            compression.extend(model.wide_compression(
                                layer,
                                start + base,
                                base..limit,
                                |i| &rotations[base + i][1].forward,
                                None,
                                kv_only,
                            )?);
                        }
                        let steps = compression
                            .iter()
                            .zip(&phases)
                            .enumerate()
                            .map(|(i, (state, (forward, inverse)))| {
                                state.step(layer, start + first + i, forward, inverse)
                            })
                            .collect::<Vec<_>>();
                        if kv_only {
                            model.gpu.store_ordered_kv(first, &steps, NORM_EPS)?;
                        } else {
                            model
                                .gpu
                                .attend_ordered_batch(first, &steps, part, NORM_EPS, strength)?;
                        }
                    }
                    Ok::<_, io::Error>(())
                },
            )?;
            // The next wide batch clears layers 21.. before reading them.
            // Keep layer 20 attention for its local ring as well as shared KV.
            if kv_only {
                self.upper_rows_skipped += n;
                return Ok(None);
            }
            self.measure(
                |p| &mut p.connections_and_norm_ns,
                |m| m.ordered_coefficients(layer, part + 1, &mut stats),
            )?;
            self.measure(
                |p| &mut p.moe_ns,
                |m| m.residual_moe(layer, n, part + 1, false),
            )?;
            if let Some(capture) = &mut self.dspark_capture {
                capture.capture_batch(&mut self.gpu, layer, start, n, &mut engram)?;
            }
        }
        let mut last = TokenState {
            streams: vec![0.; STREAMS * DIM],
            pre: [0.; STREAMS],
            phases: rotations.pop().expect("nonempty prefill"),
        };
        last.pre.copy_from_slice(&stats[n - 1][..STREAMS]);
        self.gpu.read_residual_streams(n - 1, &mut last.streams)?;
        Ok(Some(last))
    }
}
