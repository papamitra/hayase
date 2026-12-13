//! DeepSeek V4.1 two-level compressed attention index.
use super::{CONTEXT, DeepSeek41, QUERY_RANK, block, invalid, meta_array, rotary, rotary_sin_cos};
use crate::{
    gguf::{Gguf, Value},
    packed_gpu::{IndexInput, IndexKeys},
};
use std::{io, ops::Range};

const SOURCES: [usize; 8] = [2, 8, 14, 20, 24, 28, 32, 36];
const CANDIDATE: usize = 20;
const BLOCK: usize = 8;
const BLOCKS: usize = 2048;
const TOP: usize = 512;
const HEADS: usize = 32;
const WIDTH: usize = 128;

pub(super) fn source(layer: usize) -> bool {
    SOURCES.contains(&layer)
}

#[derive(Default)]
struct Selection {
    candidates: Vec<bool>,
    rows: Vec<u32>,
}

fn best(mut ids: Vec<u32>, scores: &[f32], limit: usize) -> Vec<u32> {
    if ids.len() > limit {
        ids.select_nth_unstable_by(limit, |&a, &b| {
            scores[b as usize]
                .total_cmp(&scores[a as usize])
                .then(a.cmp(&b))
        });
        ids.truncate(limit);
    }
    ids.sort_unstable();
    ids
}

impl Selection {
    fn update(&mut self, layer: usize, scores: &[f32]) {
        if layer == CANDIDATE {
            self.candidates.clear();
            if scores.len() > BLOCKS * BLOCK {
                let mut blocks: Vec<_> = scores
                    .chunks(BLOCK)
                    .map(|c| c.iter().copied().fold(f32::NEG_INFINITY, f32::max))
                    .collect();
                *blocks.last_mut().unwrap() = f32::INFINITY;
                self.candidates.resize(blocks.len(), false);
                for i in best((0..blocks.len() as u32).collect(), &blocks, BLOCKS) {
                    self.candidates[i as usize] = true;
                }
            }
        }
        let ids = (0..scores.len() as u32)
            .filter(|&id| {
                layer <= CANDIDATE
                    || self.candidates.is_empty()
                    || self.candidates[id as usize / BLOCK]
            })
            .collect();
        self.rows = best(ids, scores, TOP);
    }
}

pub(super) struct Index {
    keys: Vec<IndexKeys>,
    // Prefill visits layers before moving to the next chunk. Keep one selection per query.
    slots: Vec<Selection>,
}
impl Index {
    pub(super) fn reserve_queries(&mut self, width: usize) {
        if width > self.slots.len() {
            self.slots.resize_with(width, Selection::default);
        }
    }

    pub(super) fn reserve(
        model: &Gguf,
        context: usize,
        ratios: &[u64],
        half: bool,
    ) -> io::Result<Option<Self>> {
        if context <= TOP {
            return Ok(None);
        }
        for (name, value) in [
            ("head_count", HEADS),
            ("key_length", WIDTH),
            ("candidate_source_layer", CANDIDATE),
            ("candidate_block_size", BLOCK),
            ("candidate_top_k_blocks", BLOCKS),
        ] {
            if model
                .metadata
                .get(&format!("deepseek41.attention.indexer.{name}"))
                .and_then(Value::as_u64)
                != Some(value as u64)
            {
                return Err(invalid("unsupported sparse index geometry"));
            }
        }
        if meta_array(model, "deepseek41.attention.indexer.source_layers")?
            != SOURCES.map(|s| s as u64)
            || ratios.iter().enumerate().any(|(i, &r)| {
                r != match i {
                    0..=1 => 0,
                    2..=19 => 2,
                    _ => 1,
                }
            })
        {
            return Err(invalid("unsupported sparse index schedule"));
        }
        let keys = SOURCES[..4]
            .iter()
            .map(|&layer| IndexKeys::reserve(context / ratios[layer] as usize, half))
            .collect::<io::Result<_>>()?;
        Ok(Some(Self {
            keys,
            slots: (0..CONTEXT).map(|_| Selection::default()).collect(),
        }))
    }
}

impl DeepSeek41<'_> {
    fn bank(&self, layer: usize) -> usize {
        SOURCES[..4]
            .iter()
            .position(|&l| l == self.sources[layer])
            .unwrap()
    }
    pub(super) fn store_index_key(
        &mut self,
        layer: usize,
        position: usize,
        latent: &[f32],
    ) -> io::Result<()> {
        let ratio = self.ratios[layer] as usize;
        if self.context / ratio <= TOP {
            return Ok(());
        }
        let mut key = self.matrix(&block(layer, "indexer.attn_k.weight"), 0, latent, WIDTH)?;
        self.norm(&block(layer, "indexer.k_norm.weight"), &mut key)?;
        rotary(&mut key, &rotary_sin_cos(position + 1 - ratio, true, false));
        self.index.as_ref().unwrap().keys[self.bank(layer)].store(
            &mut self.gpu,
            position / ratio,
            &key,
        )
    }
    pub(super) fn select_rows(
        &mut self,
        layer: usize,
        position: usize,
        input: super::ActivationRow<'_>,
        visible: usize,
    ) -> io::Result<Option<Vec<u32>>> {
        if visible <= TOP {
            return Ok(None);
        }
        let slot = position % self.index.as_ref().unwrap().slots.len();
        if source(layer) {
            let (mut qr, w) = self.compression_pair(
                input,
                (&block(layer, "attn_q_a.weight"), QUERY_RANK),
                Some((&block(layer, "indexer.proj.weight"), HEADS)),
            )?;
            self.norm(&block(layer, "attn_q_a_norm.weight"), &mut qr)?;
            let mut q = self.matrix(
                &block(layer, "indexer.attn_q_b.weight"),
                0,
                &qr,
                HEADS * WIDTH,
            )?;
            let phases = rotary_sin_cos(position, true, false);
            for head in q.chunks_exact_mut(WIDTH) {
                rotary(head, &phases);
            }
            let mut scores = vec![0.; visible];
            let bank = self.bank(layer);
            let index = self.index.as_mut().unwrap();
            index.keys[bank].scores(&mut self.gpu, &q, &w, &mut scores)?;
            index.slots[slot].update(layer, &scores);
        }
        Ok(Some(self.index.as_ref().unwrap().slots[slot].rows.clone()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn candidate_filter_pins_last_partial_block_and_preserves_time_order() {
        let mut selection = Selection::default();
        let mut scores: Vec<_> = (0..262143).map(|i| -(i as f32)).collect();
        selection.update(20, &scores);
        assert_eq!(selection.rows, (0..512).collect::<Vec<_>>());
        assert_eq!(selection.candidates.iter().filter(|&&x| x).count(), BLOCKS);
        scores[20000] = 1e6;
        *scores.last_mut().unwrap() = 1e5;
        selection.update(24, &scores);
        assert_eq!(selection.rows.last(), Some(&262142));
        assert!(!selection.rows.contains(&20000));
        selection.update(20, &scores[..513]);
        assert!(selection.candidates.is_empty());
        assert_eq!(selection.rows.len(), TOP);
    }
}

impl DeepSeek41<'_> {
    fn index_matrix(
        &mut self,
        layer: usize,
        role: &str,
        x: IndexInput<'_>,
        cols: usize,
        rows: usize,
    ) -> io::Result<Vec<f32>> {
        self.gpu
            .index_projection(self.model, &block(layer, role), x, cols, rows)
    }

    // Combine complete compressor groups only. A group split across requests
    // continues through the scalar path with its original pending state.
    fn compress_batch(
        &mut self,
        layer: usize,
        start: usize,
        inputs: Range<usize>,
        ratio: usize,
    ) -> io::Result<Vec<Vec<f32>>> {
        use super::{DIM, HEAD_DIM, apply_rms, sigmoid};
        let latent = self.index_matrix(
            layer,
            "attn_compressor_kv.weight",
            IndexInput::Residual(inputs.clone()),
            DIM,
            HEAD_DIM,
        )?;
        let mut values = if ratio == 2 {
            let gates = self.index_matrix(
                layer,
                "attn_compressor_gate.weight",
                IndexInput::Residual(inputs.clone()),
                DIM,
                HEAD_DIM,
            )?;
            let mut combined = Vec::with_capacity(latent.len() / 2);
            for (v, g) in latent
                .chunks_exact(2 * HEAD_DIM)
                .zip(gates.chunks_exact(2 * HEAD_DIM))
            {
                for i in 0..HEAD_DIM {
                    let weight = sigmoid(g[i + HEAD_DIM] - g[i]);
                    combined.push(v[i] * (1. - weight) + v[i + HEAD_DIM] * weight);
                }
            }
            combined
        } else {
            latent
        };
        let norm = self.vector(&block(layer, "attn_compressor_norm.weight"), HEAD_DIM)?;
        for v in values.chunks_exact_mut(HEAD_DIM) {
            apply_rms(&norm, v);
        }
        if self.context / ratio > TOP {
            let mut keys = self.index_matrix(
                layer,
                "indexer.attn_k.weight",
                IndexInput::Host(&values),
                HEAD_DIM,
                WIDTH,
            )?;
            let norm = self.vector(&block(layer, "indexer.k_norm.weight"), WIDTH)?;
            for (i, key) in keys.chunks_exact_mut(WIDTH).enumerate() {
                apply_rms(&norm, key);
                rotary(key, &rotary_sin_cos(start + i * ratio, true, false));
            }
            self.index.as_ref().unwrap().keys[self.bank(layer)].store_batch(
                &mut self.gpu,
                start / ratio,
                &keys,
            )?;
        }
        let mut result = Vec::with_capacity(values.len() / HEAD_DIM);
        for (i, v) in values.chunks_exact_mut(HEAD_DIM).enumerate() {
            rotary(v, &rotary_sin_cos(start + i * ratio, true, false));
            result.push(v.to_vec());
        }
        self.attention[layer]
            .compressed
            .resize_with((start + inputs.len()) / ratio, Vec::new);
        Ok(result)
    }

    fn select_batch(
        &mut self,
        layer: usize,
        start: usize,
        inputs: Range<usize>,
        ratio: usize,
    ) -> io::Result<()> {
        use super::{DIM, apply_rms};
        let count = (start + inputs.len()) / ratio;
        let mut low = self.index_matrix(
            layer,
            "attn_q_a.weight",
            IndexInput::Residual(inputs.clone()),
            DIM,
            QUERY_RANK,
        )?;
        let norm = self.vector(&block(layer, "attn_q_a_norm.weight"), QUERY_RANK)?;
        for v in low.chunks_exact_mut(QUERY_RANK) {
            apply_rms(&norm, v);
        }
        let mut q = self.index_matrix(
            layer,
            "indexer.attn_q_b.weight",
            IndexInput::Host(&low),
            QUERY_RANK,
            HEADS * WIDTH,
        )?;
        for (i, query) in q.chunks_exact_mut(HEADS * WIDTH).enumerate() {
            let phases = rotary_sin_cos(start + i, true, false);
            for head in query.chunks_exact_mut(WIDTH) {
                rotary(head, &phases);
            }
        }
        let w = self.index_matrix(
            layer,
            "indexer.proj.weight",
            IndexInput::Residual(inputs),
            DIM,
            HEADS,
        )?;
        let bank = self.bank(layer);
        let index = self.index.as_mut().unwrap();
        let scores = index.keys[bank].score_batch(&mut self.gpu, &q, &w, count)?;
        let slots = index.slots.len();
        for (i, row) in scores.chunks_exact(count).enumerate() {
            // The shared key matrix includes the last query's history. Earlier
            // queries may rank only keys committed through their own position.
            let visible = (start + i + 1) / ratio;
            if visible > TOP {
                index.slots[(start + i) % slots].update(layer, &row[..visible]);
            }
        }
        Ok(())
    }

    pub(super) fn wide_compression(
        &mut self,
        layer: usize,
        start: usize,
        inputs: Range<usize>,
    ) -> io::Result<Vec<super::DeviceCompression>> {
        use super::{ActivationRow, DeviceCompression};
        let ratio = self.ratios[layer] as usize;
        let rows = inputs.len();
        let src = self.sources[layer];
        if ratio == 0
            || !start.is_multiple_of(ratio)
            || !rows.is_multiple_of(ratio)
            || self.index.is_none()
            || self.attention[layer].pending.is_some()
            || !source(layer)
        {
            return inputs
                .enumerate()
                .map(|(i, row)| {
                    self.prepare_compression_from(layer, start + i, ActivationRow::Residual(row))
                })
                .collect();
        }
        let mut latents = if src == layer {
            self.compress_batch(layer, start, inputs.clone(), ratio)?
        } else {
            Vec::new()
        }
        .into_iter();
        if (start + rows) / ratio > TOP {
            self.select_batch(layer, start, inputs, ratio)?;
        }
        let index = self.index.as_ref().unwrap();
        let mut result = Vec::with_capacity(rows);
        for pos in start..start + rows {
            let visible = (pos + 1) / ratio;
            let selected =
                (visible > TOP).then(|| index.slots[pos % index.slots.len()].rows.clone());
            let appended = if (pos + 1).is_multiple_of(ratio) {
                latents.next()
            } else {
                None
            };
            result.push(DeviceCompression {
                visible,
                selected,
                appended,
            });
        }
        Ok(result)
    }
}
