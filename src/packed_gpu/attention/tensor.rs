//! GB10 Q8_0 projections. Only independent matrix work is batched.
//! KV writes and attention still advance one token at a time.
use super::*;

unsafe extern "C" {
    fn ds_gpu_rms_pack_batch(
        values: *mut c_void,
        weights: *const c_void,
        width: u32,
        epsilon: f32,
        packed: *mut c_void,
        tokens: u32,
    ) -> i32;
    fn ds_gpu_tensor_q8(
        weights: *const c_void,
        packed: *const c_void,
        output: *mut c_void,
        rows: u32,
        columns: u32,
        groups: u32,
        tokens: u32,
    ) -> i32;
}

impl PackedMatvec {
    pub(crate) fn supports_projection_batch(&self, layer: usize, tokens: usize) -> bool {
        let Some(state) = &self.attention else {
            return false;
        };
        let Some(pair) = &state.pair else {
            return false;
        };
        let Some(layer) = state.layers.get(layer) else {
            return false;
        };
        let q = layer.query;
        let o = layer.output;
        let shape = state.options;
        (8..=pair.capacity).contains(&tokens)
            && tokens <= self.residual_rows()
            && shape.input == self.residual_width()
            && q.rank == pair.rank
            && self.query_q8_input.is_some()
            && self.q8_attention_output
            && [q.q_a, q.kv, q.q_b, o.grouped, o.dense]
                .iter()
                .all(|m| m.kind == TensorType::Q8_0 && m.rows.is_multiple_of(64))
            && [shape.input, q.rank, o.columns, o.grouped.rows]
                .iter()
                .all(|n| n.is_multiple_of(32))
            && o.grouped.rows.is_multiple_of(64 * o.groups)
    }

    fn tensor_project(
        &mut self,
        matrix: ResidentProjection,
        packed: *const c_void,
        output: *mut c_void,
        columns: usize,
        groups: usize,
        tokens: usize,
    ) -> io::Result<()> {
        self.launch("Q8 Tensor Core projection", |_| unsafe {
            ds_gpu_tensor_q8(
                matrix.weights,
                packed,
                output,
                (matrix.rows / groups) as u32,
                columns as u32,
                groups as u32,
                tokens as u32,
            )
        })?;
        if let Some(profile) = &mut self.profile {
            profile.stats.resident_weight_calls += 1;
            profile.stats.resident_weight_bytes += matrix.bytes;
            profile.stats.dense_q8_projections += tokens as u64;
            profile.stats.tensor_q8_calls += 1;
        }
        Ok(())
    }

    pub(crate) fn attend_residual_batch(
        &mut self,
        steps: &[AttentionStep<'_>],
        part: usize,
        epsilon: f32,
        strength: f32,
    ) -> io::Result<()> {
        let n = steps.len();
        let first = steps
            .first()
            .ok_or_else(|| io::Error::other("empty attention batch"))?;
        let work = self.attention_run(first)?;
        if !self.supports_projection_batch(first.layer, n) {
            return Err(io::Error::other("unsupported attention batch"));
        }
        for (i, step) in steps.iter().enumerate().skip(1) {
            if step.layer != first.layer || step.position != first.position + i {
                return Err(io::Error::other("invalid attention batch order"));
            }
            self.attention_run(step)?;
        }
        let q = work.layer.query;
        let o = work.layer.output;
        let scratch = self.attention_pair_scratch()?;
        let mut offset = 0;
        let mut take = |width| {
            let ptr = scratch.buffer.at(offset * size_of::<f32>());
            offset += n * width;
            ptr
        };
        let input = work.shape.input;
        let query = work.shape.heads * WIDTH;
        let output = take(input);
        let low = take(q.rank);
        let kv = take(WIDTH);
        let queries = take(query);
        let attended = take(query);
        let packed = scratch.q8.address;
        let row = |ptr: *mut c_void, i: usize, width: usize| {
            ptr.wrapping_add(i * width * size_of::<f32>())
        };
        let pack = |gpu: &mut Self, src: *const c_void, width: usize| {
            gpu.launch("pack Q8 projection batch", |_| unsafe {
                ds_gpu_pack_dense_q8(src, packed, (n * width) as u32)
            })
        };
        pack(self, self.residual_hidden(0), input)?;
        self.tensor_project(q.q_a, packed, low, input, 1, n)?;
        self.tensor_project(q.kv, packed, kv, input, 1, n)?;
        self.launch("normalize and pack Q8 query batch", |_| unsafe {
            ds_gpu_rms_pack_batch(low, q.norm, q.rank as u32, epsilon, packed, n as u32)
        })?;
        self.tensor_project(q.q_b, packed, queries, q.rank, 1, n)?;
        for (i, step) in steps.iter().enumerate() {
            self.store_compressed(work, step, output)?;
            self.compute_attention(
                work,
                step,
                [
                    row(queries, i, query),
                    row(kv, i, WIDTH),
                    row(attended, i, query),
                ],
                epsilon,
            )?;
        }
        // Queries are dead. Use that allocation for the narrower output of projection A.
        pack(self, attended, query)?;
        self.tensor_project(o.grouped, packed, queries, o.columns, o.groups, n)?;
        pack(self, queries, o.grouped.rows)?;
        self.tensor_project(o.dense, packed, output, o.grouped.rows, 1, n)?;
        if let Some(profile) = &mut self.profile {
            let rounded = &mut profile.stats.attention_rounding;
            rounded.q_a_kv_q8_1_pairs += n as u64;
            rounded.q_b_q8_1 += n as u64;
            rounded.output_a_q8_1 += n as u64;
            rounded.output_b_q8_1 += n as u64;
        }
        self.remove_residual_directions(output, n, input, strength)?;
        self.expand_residual(0, n, part, output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::packed_gpu::{check, ds_gpu_download, ds_gpu_upload};

    fn upload(bytes: &[u8]) -> io::Result<Buffer> {
        let device = Buffer::new(bytes.len())?;
        check("upload tensor test", unsafe {
            ds_gpu_upload(device.address, bytes.as_ptr().cast(), bytes.len())
        })?;
        Ok(device)
    }

    #[test]
    #[ignore = "requires GB10"]
    fn grouped_q8_mma_respects_token_and_group_boundaries() -> io::Result<()> {
        const ROWS: usize = 128;
        const GROUPS: usize = 3;
        const BLOCKS: usize = 5;
        const TOKENS: usize = 128;
        const WIDTH: usize = GROUPS * ROWS;
        // Powers of two keep the CPU sum exact and exercise signed Q8_0 scales.
        let mut weights = vec![0u8; WIDTH * BLOCKS * 34];
        for (i, b) in weights.chunks_exact_mut(34).enumerate() {
            b[1] = if i % 3 == 0 { 0xb8 } else { 0x3c };
            for (j, x) in b[2..].iter_mut().enumerate() {
                *x = ((i * 19 + j * 7) % 251) as u8;
            }
        }
        let mut inputs = vec![0u8; TOKENS * GROUPS * BLOCKS * 36];
        for (i, b) in inputs.chunks_exact_mut(36).enumerate() {
            b[1] = if i % 5 == 0 { 0x34 } else { 0x3c };
            for (j, x) in b[4..].iter_mut().enumerate() {
                *x = ((i * 17 + j * 23) % 253) as u8;
            }
        }
        let expected = (0..TOKENS * WIDTH)
            .map(|i| {
                let mut sum = 0.0;
                for k in 0..BLOCKS {
                    let w = &weights[((i % WIDTH) * BLOCKS + k) * 34..];
                    let x = &inputs[((i / ROWS) * BLOCKS + k) * 36..];
                    let dot: i32 = (0..32)
                        .map(|j| i32::from(w[2 + j] as i8) * i32::from(x[4 + j] as i8))
                        .sum();
                    let scale = if w[1] == 0xb8 { -0.5 } else { 1.0 };
                    sum += dot as f32 * scale * if x[1] == 0x34 { 0.25 } else { 1.0 };
                }
                sum
            })
            .collect::<Vec<_>>();
        let (w, x) = (upload(&weights)?, upload(&inputs)?);
        for n in [8, 9, 16, 27, 32, 63, 64, 65, 127, 128] {
            let bytes = (n + 1) * WIDTH * size_of::<f32>();
            let out = upload(&vec![0; bytes])?;
            check("launch grouped Tensor Core test", unsafe {
                ds_gpu_tensor_q8(
                    w.address,
                    x.address,
                    out.address,
                    ROWS as u32,
                    (BLOCKS * 32) as u32,
                    GROUPS as u32,
                    n as u32,
                )
            })?;
            let mut actual = vec![0f32; (n + 1) * WIDTH];
            check("read tensor test", unsafe {
                ds_gpu_download(actual.as_mut_ptr().cast(), out.address, bytes)
            })?;
            for (i, &value) in actual[..n * WIDTH].iter().enumerate() {
                assert_eq!(value, expected[i], "token count {n}, output {i}");
            }
            assert!(actual[n * WIDTH..].iter().all(|&x| x == 0.0));
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires GB10"]
    fn batch_rms_q8_is_bitwise_equal_to_single_queries() -> io::Result<()> {
        const DIM: usize = 1280;
        const N: usize = 65;
        let src = (0..DIM * N)
            .flat_map(|i| (((i * 137 % 431) as f32 - 215.0) / 64.0).to_le_bytes())
            .collect::<Vec<_>>();
        let weights = (0..DIM)
            .flat_map(|i| (0.5 + (i % 43) as f32 / 32.0).to_le_bytes())
            .collect::<Vec<_>>();
        let input = upload(&src)?;
        let norm = upload(&weights)?;
        let stride = DIM / 32 * 36;
        let output = Buffer::new(N * stride)?;
        let mut expected = vec![0u8; N * stride];
        let mut actual = vec![0u8; N * stride];
        unsafe {
            for i in 0..N {
                check(
                    "single Q8 RMS",
                    ds_gpu_rms_pack_dense_q8(
                        input.at(i * DIM * 4),
                        norm.address,
                        DIM as u32,
                        1e-6,
                        output.at(i * stride),
                    ),
                )?;
            }
            check(
                "read reference",
                ds_gpu_download(expected.as_mut_ptr().cast(), output.address, expected.len()),
            )?;
            let batch = Buffer::new(N * stride)?;
            check(
                "batched Q8 RMS",
                ds_gpu_rms_pack_batch(
                    input.address,
                    norm.address,
                    DIM as u32,
                    1e-6,
                    batch.address,
                    N as u32,
                ),
            )?;
            check(
                "read batch",
                ds_gpu_download(actual.as_mut_ptr().cast(), batch.address, actual.len()),
            )?;
        }
        assert!(expected == actual);
        Ok(())
    }
}
