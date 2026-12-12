use rayon::prelude::*;

use super::{HEAD_DIM, HEADS, RotaryPhases, rotary};

const HEADS_PER_GROUP: usize = 4;
const _: () = assert!(HEADS.is_multiple_of(HEADS_PER_GROUP));

pub(super) struct AttentionHeads<'a> {
    pub raw: &'a [Vec<f32>],
    pub compressed: &'a [Vec<f32>],
    pub sink: &'a [f32],
    pub phases: &'a RotaryPhases,
}

impl AttentionHeads<'_> {
    pub(super) fn compute(
        &self,
        query: &[f32],
        attended: &mut [f32],
        workers: Option<&rayon::ThreadPool>,
        grouped: bool,
    ) {
        if grouped {
            Self::visit(
                query,
                attended,
                workers,
                HEAD_DIM * HEADS_PER_GROUP,
                |(group, (heads, output))| self.score_group(group, heads, output),
            );
        } else {
            Self::visit(
                query,
                attended,
                workers,
                HEAD_DIM,
                |(head, (query, output))| self.score_head(head, query, output),
            );
        }
    }

    fn visit(
        query: &[f32],
        attended: &mut [f32],
        workers: Option<&rayon::ThreadPool>,
        width: usize,
        attend: impl Fn((usize, (&[f32], &mut [f32]))) + Sync + Send,
    ) {
        if let Some(workers) = workers {
            workers.install(|| {
                query
                    .par_chunks_exact(width)
                    .zip(attended.par_chunks_exact_mut(width))
                    .enumerate()
                    .for_each(attend)
            });
        } else {
            query
                .chunks_exact(width)
                .zip(attended.chunks_exact_mut(width))
                .enumerate()
                .for_each(attend);
        }
    }

    fn rows(&self) -> impl Iterator<Item = &[f32]> + Clone {
        self.raw.iter().chain(self.compressed).map(Vec::as_slice)
    }

    fn score_head(&self, head: usize, query: &[f32], output: &mut [f32]) {
        let mut query = query.to_vec();
        rotary(&mut query, &self.phases.forward);
        let scores: Vec<_> = self
            .rows()
            .map(|row| {
                row.iter().zip(&query).map(|(k, q)| k * q).sum::<f32>() / (HEAD_DIM as f32).sqrt()
            })
            .collect();
        self.apply_scores(head, scores.iter().copied(), output);
    }

    fn score_group(&self, group: usize, heads: &[f32], output: &mut [f32]) {
        // Lay out the same feature of several independent heads in adjacent lanes.
        let mut queries = [[0.0; HEADS_PER_GROUP]; HEAD_DIM];
        for (lane, query) in heads.chunks_exact(HEAD_DIM).enumerate() {
            let mut rotated = [0.0; HEAD_DIM];
            rotated.copy_from_slice(query);
            rotary(&mut rotated, &self.phases.forward);
            for (value, features) in rotated.into_iter().zip(&mut queries) {
                features[lane] = value;
            }
        }
        let scores: Vec<_> = self
            .rows()
            .map(|row| {
                // Match f32::sum's initial value and preserve feature order in each head.
                let mut values = [-0.0; HEADS_PER_GROUP];
                for (&key, query) in row.iter().zip(&queries) {
                    for lane in 0..HEADS_PER_GROUP {
                        values[lane] += key * query[lane];
                    }
                }
                for value in &mut values {
                    *value /= (HEAD_DIM as f32).sqrt();
                }
                values
            })
            .collect();
        for (lane, output) in output.chunks_exact_mut(HEAD_DIM).enumerate() {
            self.apply_scores(
                group * HEADS_PER_GROUP + lane,
                scores.iter().map(|score| score[lane]),
                output,
            );
        }
    }

    fn apply_scores(
        &self,
        head: usize,
        scores: impl Iterator<Item = f32> + Clone,
        output: &mut [f32],
    ) {
        let sink = self.sink[head];
        let max = scores.clone().fold(sink, f32::max);
        // The sink has a score and contributes a zero value.
        let mut normalizer = (sink - max).exp();
        for (row, score) in self.rows().zip(scores) {
            let weight = (score - max).exp();
            normalizer += weight;
            for (value, source) in output.iter_mut().zip(row) {
                *value += weight * source;
            }
        }
        for value in output.iter_mut() {
            *value /= normalizer;
        }
        rotary(output, &self.phases.inverse);
    }
}
