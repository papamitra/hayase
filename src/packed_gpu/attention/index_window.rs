//! GPU-resident compression, draft rollback and sparse row selection on HIP.
use super::*;

unsafe extern "C" {
    fn ds_gpu_compress_window(
        out: *mut c_void,
        journal: *mut c_void,
        v: *const c_void,
        g: *const c_void,
        start: u32,
        n: u32,
        norm: *const c_void,
        epsilon: f32,
    ) -> i32;
    fn ds_gpu_finish_window(
        values: *mut c_void,
        keys: *mut c_void,
        bank: *mut c_void,
        half: bool,
        norm: *const c_void,
        epsilon: f32,
        host: *const f32,
        n: u32,
        pair: crate::packed_gpu::AqlPair,
        weights: *const c_void,
    ) -> i32;
}

impl IndexKeys {
    pub(crate) fn reserve_window(
        &mut self,
        gpu: &mut PackedMatvec,
        norms: &[f32],
    ) -> io::Result<()> {
        if norms.len() != 640 {
            return Err(io::Error::other("invalid index norms"));
        }
        // Two norms, eight uncommitted pairs and four six-row projection buffers.
        let buf = Buffer::new((640 + 8192 + 4 * 6 * 512) * 4)?;
        gpu.upload_activation(buf.address, norms)?;
        if gpu.index_rows.is_none() && std::env::var("HAYASE_INDEX_TOP").as_deref() != Ok("0") {
            gpu.index_rows = Some(Buffer::new(128 * (TOP + 2048) * 4)?);
        }
        self.window = Some(buf);
        Ok(())
    }
    pub(crate) fn has_window(&self) -> bool {
        self.window.is_some()
    }

    // A verification window can start with a half pair left by CPU prefill.
    pub(crate) fn seed_pending(
        &self,
        gpu: &mut PackedMatvec,
        pos: usize,
        v: &[f32],
        g: &[f32],
    ) -> io::Result<()> {
        if v.len() != 512 || g.len() != 512 {
            return Err(io::Error::other("invalid pending pair"));
        }
        let buf = self
            .window
            .as_ref()
            .ok_or_else(|| io::Error::other("missing compression journal"))?;
        let mut pair = [0f32; 1024];
        pair[..512].copy_from_slice(v);
        pair[512..].copy_from_slice(g);
        gpu.upload_activation(buf.at((640 + pos / 2 % 8 * 1024) * 4), &pair)
    }

    pub(crate) fn pending_pair(
        &self,
        gpu: &mut PackedMatvec,
        pos: usize,
    ) -> io::Result<(Vec<f32>, Vec<f32>)> {
        let buf = self
            .window
            .as_ref()
            .ok_or_else(|| io::Error::other("missing compression journal"))?;
        let mut v = vec![0f32; 1024];
        gpu.download_bytes(
            buf.at((640 + pos / 2 % 8 * 1024) * 4),
            v.as_mut_ptr().cast(),
            4096,
        )?;
        let g = v.split_off(512);
        Ok((v, g))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn compress_window(
        &self,
        gpu: &mut PackedMatvec,
        model: &Gguf,
        layer: usize,
        names: [&str; 3],
        inputs: Range<usize>,
        start: usize,
        ratio: usize,
        phases: &[[[f32; 2]; 32]],
        epsilon: f32,
    ) -> io::Result<bool> {
        let Some(buf) = &self.window else {
            return Ok(false);
        };
        let n = inputs.len();
        if !(1..=6).contains(&n)
            || inputs.end > gpu.residual_rows()
            || gpu.residual_width() != 5120
            || !matches!(ratio, 1 | 2)
        {
            return Ok(false);
        }
        let first = start / ratio;
        let count = (start + n) / ratio - first;
        let Some(state) = &gpu.attention else {
            return Ok(false);
        };
        let Some(source) = state.layers[layer].compressed_source else {
            return Ok(false);
        };
        let banks = state.compressed.as_ref().unwrap();
        let capacity = banks.layout[source].1;
        let kv = banks.bank(source);
        let half = state.options.half_kv;
        if phases.len() != count
            || first + count > capacity
            || first + count > self.scores.bytes / 4
        {
            return Err(io::Error::other("invalid compressor range"));
        }
        for (i, name) in names.iter().enumerate() {
            if i == 1 && ratio == 1 {
                continue;
            }
            if model.tensor(name)?.kind != TensorType::Bf16 {
                return Ok(false);
            }
        }
        let hidden = gpu.residual_hidden(inputs.start);
        let [v, g, out, k] = [0, 1, 2, 3].map(|i| buf.at((640 + 8192 + i * 6 * 512) * 4));
        gpu.launch_index_projection(model, names[0], (5120, 512, n), hidden, v)?;
        if ratio == 2 {
            gpu.launch_index_projection(model, names[1], (5120, 512, n), hidden, g)?;
        }
        gpu.launch("compress index window", |_| unsafe {
            ds_gpu_compress_window(
                out,
                buf.at(640 * 4),
                v,
                if ratio == 2 { g } else { std::ptr::null() },
                start as u32,
                n as u32,
                buf.address,
                epsilon,
            )
        })?;
        // The first half of a pair only updates the rollback journal.
        if count == 0 {
            return Ok(true);
        }
        let mut weights = std::ptr::null();
        if count <= 4 && gpu.pairs.is_some() {
            // compress_window has already checked that all projections are BF16.
            let info = model.tensor(names[2])?;
            let bytes = crate::packed_gpu::matrix_bytes(info, 512, 128)?;
            let address = gpu.weight_address(model, names[2], 0, bytes, info.row_bytes, false)?;
            if address.cast::<u16>().is_aligned() {
                weights = address;
            }
        }
        if weights.is_null() {
            gpu.launch_index_projection(model, names[2], (512, 128, count), out, k)?;
        }
        let bank = self.keys.at(first * 128 * if self.half { 2 } else { 4 });
        gpu.launch("finish compressed keys", |gpu| unsafe {
            ds_gpu_finish_window(
                out,
                k,
                bank,
                self.half,
                buf.at(512 * 4),
                epsilon,
                phases.as_ptr().cast(),
                count as u32,
                gpu.aql_pair(),
                weights,
            )
        })?;
        gpu.launch("store compressed window", |_| unsafe {
            ds_gpu_store_compressed_rows(
                kv[0],
                kv[1],
                out,
                capacity as u32,
                first as u32,
                count as u32,
                half,
            )
        })?;
        Ok(true)
    }
}

unsafe extern "C" {
    fn ds_gpu_index_blocks(
        scores: *const c_void,
        start: u32,
        n: u32,
        blocks: *mut c_void,
        scratch: *mut c_void,
    ) -> i32;
    fn ds_gpu_index_compact(
        scores: *const c_void,
        start: u32,
        n: u32,
        rows: *mut c_void,
        map: *const c_void,
    ) -> i32;
    fn ds_gpu_index_top(
        scores: *const c_void,
        stride: u32,
        start: u32,
        ratio: u32,
        n: u32,
        rows: *mut c_void,
    ) -> i32;
}

impl IndexKeys {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn select_window(
        &self,
        gpu: &mut PackedMatvec,
        model: &Gguf,
        names: [&str; 3],
        inputs: Range<usize>,
        layer: usize,
        build_blocks: bool,
        compact: bool,
        start: usize,
        ratio: usize,
        phases: &[[[f32; 2]; 32]],
        epsilon: f32,
    ) -> io::Result<bool> {
        let n = inputs.len();
        let Some(ids) = gpu.index_rows.as_ref().map(|b| b.address) else {
            return Ok(false);
        };
        let Some(scratch) = gpu.prefill.as_ref() else {
            return Ok(false);
        };
        let visible = (start + n) / ratio;
        let rows = if compact { 16384 } else { visible };
        let extra = if build_blocks { rows.div_ceil(8) } else { 0 };
        let blocks = ids.wrapping_byte_add(128 * TOP * 4);
        let map = if compact {
            blocks.wrapping_byte_add(start % 128 * 2048 * 4)
        } else {
            std::ptr::null_mut()
        };
        if !(1..=6).contains(&n)
            || visible > self.scores.bytes / 4
            || (rows + extra) * n * 4 > scratch.index_scratch_bytes()
        {
            return Ok(false);
        }
        let (q, w, dst) = (
            scratch.output.address,
            scratch.input.address,
            scratch.contributions.address,
        );
        let low = super::super::IndexLow::Resident {
            name: names[0],
            layer,
            epsilon,
        };
        if !gpu.project_index_queries(model, [names[1], names[2]], inputs, low, phases)? {
            return Ok(false);
        }
        gpu.launch("device index scores", |g| unsafe {
            super::super::prefill::ds_gpu_index_scores(
                self.keys.address,
                q,
                w,
                dst,
                rows as u32,
                n as u32,
                self.half,
                g.wmma_index,
                map,
                visible as u32,
            )
        })?;
        if build_blocks {
            gpu.launch("select candidate blocks", |_| unsafe {
                ds_gpu_index_blocks(
                    dst,
                    start as u32,
                    n as u32,
                    blocks,
                    dst.wrapping_byte_add(rows * n * 4),
                )
            })?;
        }
        gpu.launch("device index selection", |_| unsafe {
            if compact {
                return ds_gpu_index_compact(dst, start as u32, n as u32, ids, map);
            }
            ds_gpu_index_top(dst, rows as u32, start as u32, ratio as u32, n as u32, ids)
        })?;
        Ok(true)
    }
}

impl PackedMatvec {
    pub(crate) fn read_candidate_blocks(
        &mut self,
        pos: usize,
        blocks: &mut [u32; 2048],
    ) -> io::Result<()> {
        let src = self
            .index_row(0)?
            .wrapping_byte_add((128 * TOP + pos % 128 * 2048) * 4);
        self.download_bytes(src, blocks.as_mut_ptr().cast(), 2048 * 4)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires HIP"]
    fn aql_short_projections_match_ordered_launches() -> io::Result<()> {
        use crate::packed_gpu::{
            check, ds_gpu_batched_bf16_matvec, ds_gpu_f32_matvec_batch, ds_gpu_route_pair,
            ds_gpu_router_topk_batch,
        };

        let mut gpu = PackedMatvec::new(4, 2 * 5120, 4096)?;
        gpu.enable_aql_pairs()?;
        let input = gpu.input.address;
        let output = gpu.output.address;
        let choices = gpu.output.at(2 * 384 * 4);
        let weights = Buffer::new(384 * 5120 * 4)?;
        let bias = Buffer::new(384 * 4)?;
        let data: Vec<f32> = (0..384 * 5120)
            .map(|i| ((i * 89 % 223) as f32 - 111.) * 0.003)
            .collect();
        let bf: Vec<u16> = data.iter().map(|x| (x.to_bits() >> 16) as u16).collect();
        gpu.upload_activation(input, &data[..2 * 5120])?;
        gpu.upload_activation(bias.address, &data[..384])?;
        for bf16 in [false, true] {
            if bf16 {
                gpu.upload_values(weights.address, &bf)?;
            } else {
                gpu.upload_activation(weights.address, &data)?;
            }
            let mut run = |paired| -> io::Result<Vec<u32>> {
                gpu.upload_activation(output, &[0.; 792])?;
                if paired {
                    check("chained router", unsafe {
                        ds_gpu_route_pair(
                            gpu.aql_pair(),
                            weights.address,
                            input,
                            output,
                            bias.address,
                            choices,
                            bf16,
                        )
                    })?;
                } else {
                    check("ordered projection", unsafe {
                        if bf16 {
                            ds_gpu_batched_bf16_matvec(weights.address, input, output, 384, 5120, 2)
                        } else {
                            ds_gpu_f32_matvec_batch(weights.address, input, output, 5120, 384, 2)
                        }
                    })?;
                    check("ordered router", unsafe {
                        ds_gpu_router_topk_batch(output, bias.address, choices, 384, 6, 2)
                    })?;
                }
                let mut result = vec![0u32; 792];
                gpu.download_bytes(output, result.as_mut_ptr().cast(), 792 * 4)?;
                Ok(result)
            };
            assert_eq!(run(false)?, run(true)?);
        }

        // Switch geometry while retaining the same per-position counters.
        let phases: Vec<f32> = [0.6, 0.8].repeat(128);
        for n in [4u32, 1, 3, 2] {
            let mut run = |paired: bool| -> io::Result<Vec<u32>> {
                gpu.upload_activation(input, &data[..2048])?;
                gpu.upload_activation(output, &[0.; 1024])?;
                if !paired {
                    check("ordered key projection", unsafe {
                        ds_gpu_batched_bf16_matvec(weights.address, input, output, 128, 512, n)
                    })?;
                }
                check("finish keys", unsafe {
                    ds_gpu_finish_window(
                        input,
                        output,
                        gpu.output.at(512 * 4),
                        false,
                        bias.address,
                        1e-6,
                        phases.as_ptr(),
                        n,
                        gpu.aql_pair(),
                        if paired {
                            weights.address
                        } else {
                            std::ptr::null()
                        },
                    )
                })?;
                let mut bits = vec![0u32; 3072];
                gpu.download_bytes(output, bits.as_mut_ptr().cast(), 1024 * 4)?;
                gpu.download_bytes(input, bits[1024..].as_mut_ptr().cast(), 2048 * 4)?;
                Ok(bits)
            };
            assert_eq!(run(false)?, run(true)?);
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires HIP"]
    fn index_compression_rollback() -> io::Result<()> {
        let mut gpu = PackedMatvec::new(4, 6 * 512, 6 * 512)?;
        let src = gpu.input.address;
        let dst = gpu.output.address;
        let journal = Buffer::new(8192 * 4)?;
        let weights = Buffer::new(512 * 4)?;
        gpu.upload_activation(weights.address, &[1f32; 512])?;
        let gates = Buffer::new(6 * 512 * 4)?;
        gpu.upload_activation(gates.address, &[0f32; 6 * 512])?;
        let values = |start: usize| -> Vec<f32> {
            (0..6 * 512)
                .map(|i| ((i % 512 * 7 + (start + i / 512) * 3) % 31) as f32 - 15.)
                .collect()
        };
        let mut run = |pos: usize, n: usize| -> io::Result<()> {
            let input = values(pos);
            gpu.upload_activation(src, &input)?;
            gpu.launch("test paired journal", |_| unsafe {
                ds_gpu_compress_window(
                    dst,
                    journal.address,
                    src,
                    gates.address,
                    pos as u32,
                    n as u32,
                    weights.address,
                    1e-20,
                )
            })?;
            let mut out = vec![0f32; (n + pos % 2) / 2 * 512];
            gpu.download_bytes(dst, out.as_mut_ptr().cast(), out.len() * 4)?;
            for (i, row) in out.chunks_exact(512).enumerate() {
                let v = values(pos - pos % 2 + 2 * i);
                let mean: Vec<f32> = (0..512).map(|j| (v[j] + v[512 + j]) * 0.5).collect();
                let scale = (mean.iter().map(|x| x * x).sum::<f32>() / 512. + 1e-20)
                    .sqrt()
                    .recip();
                assert!(
                    row.iter()
                        .zip(mean)
                        .all(|(&x, y)| x.to_bits() == (y * scale).to_bits())
                );
            }
            Ok(())
        };
        for keep in 0..=6 {
            run(14, 6)?;
            run(14 + keep, 6)?;
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires HIP"]
    fn index_top_candidate_blocks() -> io::Result<()> {
        let start = 32768usize;
        let stride = start + 6;
        let mut gpu = PackedMatvec::new(4, stride * 6, 128 * 512)?;
        let blocks = Buffer::new(128 * 2048 * 4)?;
        let scratch = Buffer::new(6 * stride.div_ceil(8) * 4)?;
        let src = gpu.input.address;
        let dst = gpu.output.address;
        let scores: Vec<f32> = (0..stride * 6).map(|i| ((i * 3147) % 671) as f32).collect();
        gpu.upload_activation(src, &scores)?;
        gpu.launch("test block selection", |_| unsafe {
            ds_gpu_index_blocks(src, start as u32, 6, blocks.address, scratch.address)
        })?;
        let mut compact = Vec::new();
        let mut expected = Vec::new();
        for i in 0..6 {
            let s = &scores[i * stride..i * stride + start + i + 1];
            let mut ids = vec![0u32; 2048];
            gpu.download_bytes(blocks.at(i * 2048 * 4), ids.as_mut_ptr().cast(), 2048 * 4)?;
            let mut maxima: Vec<_> = s
                .chunks(8)
                .map(|g| g.iter().copied().fold(f32::NEG_INFINITY, f32::max))
                .collect();
            *maxima.last_mut().unwrap() = f32::INFINITY;
            let mut rank: Vec<_> = (0..maxima.len() as u32).collect();
            rank.sort_by(|&a, &b| maxima[b as usize].total_cmp(&maxima[a as usize]));
            rank.truncate(2048);
            rank.sort_unstable();
            assert_eq!(ids, rank);
            let mut rows = Vec::new();
            for b in ids {
                for j in b * 8..b * 8 + 8 {
                    compact.push(s.get(j as usize).copied().unwrap_or(f32::INFINITY));
                    if (j as usize) < s.len() {
                        rows.push(j);
                    }
                }
            }
            rows.sort_by(|&a, &b| s[b as usize].total_cmp(&s[a as usize]));
            rows.truncate(512);
            rows.sort_unstable();
            expected.extend(rows);
        }
        gpu.upload_activation(src, &compact)?;
        gpu.launch("test compact selection", |_| unsafe {
            ds_gpu_index_compact(src, start as u32, 6, dst, blocks.address)
        })?;
        let mut out = vec![0u32; 6 * 512];
        gpu.download_bytes(dst, out.as_mut_ptr().cast(), out.len() * 4)?;
        assert_eq!(out, expected);
        Ok(())
    }
    #[test]
    #[ignore = "requires HIP"]
    fn index_top_matches_host() -> io::Result<()> {
        let mut gpu = PackedMatvec::new(4, 6 * 16384, 128 * 512)?;
        for (start, ratio) in [(637, 1), (1023, 2), (16378, 1), (8190, 2)] {
            let stride = (start + 6) / ratio;
            let scores: Vec<f32> = (0..6 * stride)
                .map(|i| match i / stride {
                    0 => 0.,
                    1 => (i % 17) as f32,
                    2 => [f32::NAN, 0., -0., f32::NEG_INFINITY, f32::INFINITY][i % 5],
                    _ => ((i * 347) % 16381) as f32 - 512.,
                })
                .collect();
            let src = gpu.input.address;
            let dst = gpu.output.address;
            gpu.upload_activation(src, &scores)?;
            gpu.launch("test device selection", |_| unsafe {
                ds_gpu_index_top(src, stride as u32, start as u32, ratio as u32, 6, dst)
            })?;
            for i in 0..6 {
                let n = (start + i + 1) / ratio;
                if n <= 512 {
                    continue;
                }
                let mut ids: Vec<u32> = (0..n as u32).collect();
                let score = |id: u32| scores[i * stride + id as usize];
                ids.sort_by(|&a, &b| score(b).total_cmp(&score(a)));
                ids.truncate(512);
                ids.sort_unstable();
                let mut rows = [0u32; 512];
                gpu.download_bytes(
                    gpu.output.at((start + i) % 128 * 512 * 4),
                    rows.as_mut_ptr().cast(),
                    512 * 4,
                )?;
                assert_eq!(rows.as_slice(), ids);
            }
        }
        Ok(())
    }
}
