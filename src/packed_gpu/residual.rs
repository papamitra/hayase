use std::{ffi::c_void, io, ops::Range};

use crate::gguf::{Gguf, TensorType};

use super::{Buffer, PackedMatvec, ResidentProjection, ds_gpu_batched_bf16_matvec};

const STREAMS: usize = 4;
const COEFFICIENTS: usize = STREAMS * (STREAMS + 2);
const SCALES: usize = 3;

unsafe extern "C" {
    #[cfg(feature = "cuda")]
    fn ds_cuda_engram_gate(
        streams: *mut c_void,
        projection: *const c_void,
        weights: *const c_void,
        indices: *const c_void,
        width: u32,
        count: u32,
        eps: f32,
    ) -> i32;
    fn ds_gpu_remove_projection_directions(
        values: *mut c_void,
        basis: *const c_void,
        width: u32,
        row_stride: u32,
        rows: u32,
        rank: u32,
        strength: f32,
    ) -> i32;
    #[cfg(feature = "hip")]
    fn ds_gpu_project_and_prepare_residual(
        weights: *const c_void,
        streams: *const c_void,
        previous: *const c_void,
        parameters: *const c_void,
        scratch: *mut c_void,
        arrivals: *mut c_void,
        hidden: *mut c_void,
        coefficients: *mut c_void,
        rows: u32,
        norm_epsilon: f32,
        mix_epsilon: f32,
    ) -> i32;
    fn ds_gpu_prepare_residual(
        streams: *const c_void,
        previous: *const c_void,
        parameters: *const c_void,
        scores: *const c_void,
        hidden: *mut c_void,
        coefficients: *mut c_void,
        width: u32,
        rows: u32,
        norm_epsilon: f32,
        mix_epsilon: f32,
    ) -> i32;
    fn ds_gpu_expand_residual(
        streams: *mut c_void,
        update: *const c_void,
        coefficients: *const c_void,
        width: u32,
        rows: u32,
        ordered: bool,
    ) -> i32;
    fn ds_gpu_residual_stream_mean(
        streams: *const c_void,
        output: *mut c_void,
        width: u32,
        rows: u32,
    ) -> i32;
    fn ds_gpu_collapse_residual(
        streams: *const c_void,
        weights: *const c_void,
        output: *mut c_void,
        width: u32,
        rows: u32,
    ) -> i32;
}

pub(super) struct DeviceResidual {
    width: usize,
    rows: usize,
    projections: Vec<ResidentProjection>,
    parameters: Buffer,
    streams: Buffer,
    hidden: Buffer,
    scores: Buffer,
    coefficients: Buffer,
    removed_directions: Option<(Buffer, u32)>,
}

impl DeviceResidual {
    #[cfg(feature = "hip")]
    fn arrivals(&self) -> *mut c_void {
        self.scores
            .at(self.rows * (COEFFICIENTS + 1) * size_of::<f32>())
    }

    fn streams(&self, row: usize) -> *mut c_void {
        self.streams
            .at(row * STREAMS * self.width * size_of::<f32>())
    }

    fn hidden(&self, row: usize) -> *mut c_void {
        self.hidden.at(row * self.width * size_of::<f32>())
    }

    fn coefficients(&self, row: usize, part: usize) -> *mut c_void {
        self.coefficients
            .at((2 * row + part % 2) * COEFFICIENTS * size_of::<f32>())
    }

    pub(super) fn bytes(&self) -> usize {
        self.parameters.bytes
            + self.streams.bytes
            + self.hidden.bytes
            + self.scores.bytes
            + self.coefficients.bytes
            + self
                .removed_directions
                .as_ref()
                .map_or(0, |(basis, _)| basis.bytes)
    }
}

impl PackedMatvec {
    pub(crate) fn reserve_residual(
        &mut self,
        model: &Gguf,
        width: usize,
        rows: usize,
        names: &[String],
        parameters: &[f32],
    ) -> io::Result<()> {
        if rows == 0
            || self.attention.is_none()
            || names.len() % 2 != 0
            || parameters.len() != names.len() * (width + COEFFICIENTS + SCALES)
        {
            return Err(io::Error::other("invalid GPU residual geometry"));
        }
        let resident = self
            .resident
            .as_ref()
            .ok_or_else(|| io::Error::other("GPU residual needs resident weights"))?;
        let columns = STREAMS * width;
        let projections = names
            .iter()
            .map(|name| {
                let bf16_row = columns * size_of::<u16>();
                let bytes = bf16_row * COEFFICIENTS;
                if let Some(weights) = resident.bf16_address(name, 0, bf16_row as u64, bytes) {
                    return Ok(ResidentProjection {
                        kind: TensorType::Bf16,
                        weights,
                        bytes,
                        rows: COEFFICIENTS,
                    });
                }
                Self::resident_projection(resident, model, name, columns, COEFFICIENTS)?
                    .ok_or_else(|| io::Error::other("GPU residual needs resident mix weights"))
            })
            .collect::<io::Result<Vec<_>>>()?;
        let buffers = DeviceResidual {
            width,
            rows,
            projections,
            parameters: Buffer::new(size_of_val(parameters))?,
            streams: Buffer::new(rows * columns * size_of::<f32>())?,
            hidden: Buffer::new(rows * width * size_of::<f32>())?,
            scores: self.residual_scores(rows, width)?,
            coefficients: Buffer::new(2 * rows * COEFFICIENTS * size_of::<f32>())?,
            removed_directions: None,
        };
        self.upload_activation(buffers.parameters.address, parameters)?;
        self.reserve_router_window(rows)?;
        self.residual = Some(buffers);
        Ok(())
    }

    fn residual_scores(&mut self, rows: usize, width: usize) -> io::Result<Buffer> {
        #[cfg(feature = "hip")]
        if width == 5120 {
            // Each row needs one extra sum. Keep the counters beyond both
            // score layouts so ordinary projections cannot overwrite them.
            let scores = Buffer::new(rows * (COEFFICIENTS + 2) * size_of::<f32>())?;
            let counters = scores.at(rows * (COEFFICIENTS + 1) * size_of::<f32>());
            self.upload_values(counters, &vec![0u32; rows])?;
            return Ok(scores);
        }
        let _ = width;
        Buffer::new(rows * COEFFICIENTS * size_of::<f32>())
    }

    pub(crate) fn residual_bytes(&self) -> usize {
        self.residual.as_ref().map_or(0, DeviceResidual::bytes)
    }

    pub(crate) fn residual_rows(&self) -> usize {
        self.residual.as_ref().map_or(0, |state| state.rows)
    }

    pub(crate) fn residual_directions_bytes(&self) -> usize {
        self.residual
            .as_ref()
            .and_then(|state| state.removed_directions.as_ref())
            .map_or(0, |(basis, _)| basis.bytes)
    }

    pub(crate) fn reserve_residual_directions(
        &mut self,
        basis: &[f32],
        rank: usize,
    ) -> io::Result<()> {
        let state = self
            .residual
            .as_ref()
            .ok_or_else(|| io::Error::other("projection directions require GPU residuals"))?;
        if !(1..=4).contains(&rank) || basis.len() != state.width * rank {
            return Err(io::Error::other(
                "invalid GPU projection direction geometry",
            ));
        }
        let device = Buffer::new(size_of_val(basis))?;
        self.upload_activation(device.address, basis)?;
        self.residual
            .as_mut()
            .expect("reserved GPU residual")
            .removed_directions = Some((device, rank as u32));
        Ok(())
    }

    pub(super) fn remove_residual_directions(
        &mut self,
        output: *mut c_void,
        rows: usize,
        stride: usize,
        strength: f32,
    ) -> io::Result<()> {
        if strength == 0.0 {
            return Ok(());
        }
        let state = self.residual();
        let (basis, rank) = state
            .removed_directions
            .as_ref()
            .ok_or_else(|| io::Error::other("GPU projection directions not reserved"))?;
        let width = state.width as u32;
        let rank = *rank;
        let basis = basis.address;
        self.launch("remove directions from GPU sublayer output", |_| unsafe {
            ds_gpu_remove_projection_directions(
                output,
                basis,
                width,
                stride as u32,
                rows as u32,
                rank,
                strength,
            )
        })
    }

    fn residual(&self) -> &DeviceResidual {
        self.residual.as_ref().expect("reserved GPU residual")
    }

    pub(crate) fn retain_residual_suffix(&self, cut: usize, n: usize) -> io::Result<()> {
        unsafe extern "C" {
            fn ds_gpu_move_left(dst: *mut c_void, skip: usize, remaining: usize) -> i32;
        }
        let r = self.residual();
        if cut >= n || n > r.rows {
            return Err(io::Error::other("invalid residual suffix"));
        }
        for (dst, width) in [
            (r.streams.address, STREAMS * r.width),
            (r.coefficients.address, 2 * COEFFICIENTS),
        ] {
            let stride = width * size_of::<f32>();
            super::check("move residual suffix", unsafe {
                ds_gpu_move_left(dst, cut * stride, (n - cut) * stride)
            })?;
        }
        Ok(())
    }
    pub(crate) fn start_residual(
        &mut self,
        row: usize,
        streams: &[f32],
        pre: &[f32; STREAMS],
    ) -> io::Result<()> {
        self.write_residual_streams(row, streams)?;
        self.upload_activation(self.residual().coefficients(row, 1), pre)
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn apply_gathered_engram<const N: usize>(
        &mut self,
        model: &Gguf,
        projection: &str,
        keys: &[[u64; N]],
        weights: &[f32],
        positions: Range<usize>,
        indices: &[usize],
        eps: f32,
    ) -> io::Result<()> {
        let width = self.residual_width();
        if weights.len() != STREAMS * width
            || positions.end > self.residual_rows()
            || positions.len() != indices.len()
            || positions.is_empty()
            || indices.iter().any(|&i| i >= keys.len())
        {
            return Err(io::Error::other("invalid Engram gate geometry"));
        }
        let dst = self.gathered_projection(
            model,
            "per_layer_token_embd.weight",
            keys,
            projection,
            keys.len() * (STREAMS + 1) * width,
        )?;
        // The projection has finished using the MoE workspace. Only the
        // four gate vectors and a short token-to-key map cross from the host.
        let map: Vec<_> = indices.iter().map(|&i| i as u32).collect();
        let scratch = &self
            .prefill
            .as_ref()
            .ok_or_else(|| io::Error::other("missing Engram workspace"))?
            .contributions;
        scratch.require("Engram gate", size_of_val(weights) + size_of_val(&map[..]))?;
        let (w, ids) = (scratch.address, scratch.at(size_of_val(weights)));
        self.upload_values(w, weights)?;
        self.upload_values(ids, &map)?;
        let x = self.residual().streams(positions.start);
        self.launch("Engram gate", |_| unsafe {
            ds_cuda_engram_gate(x, dst, w, ids, width as u32, map.len() as u32, eps)
        })
    }

    pub(crate) fn read_residual_streams(
        &mut self,
        row: usize,
        streams: &mut [f32],
    ) -> io::Result<()> {
        self.download_bytes(
            self.residual().streams(row),
            streams.as_mut_ptr().cast(),
            size_of_val(streams),
        )
    }

    pub(crate) fn read_residual_means(
        &mut self,
        first: usize,
        output: &mut [f32],
    ) -> io::Result<()> {
        let state = self.residual();
        let width = state.width;
        let rows = output.len() / width;
        if rows == 0
            || !output.len().is_multiple_of(width)
            || rows > state.rows.saturating_sub(first)
        {
            return Err(io::Error::other("invalid residual mean output geometry"));
        }
        let streams = state.streams(first);
        let scratch = state.hidden(first);
        self.launch("average GPU residual streams", |_| unsafe {
            ds_gpu_residual_stream_mean(streams, scratch, width as u32, rows as u32)
        })?;
        self.download_bytes(scratch, output.as_mut_ptr().cast(), size_of_val(output))
    }

    pub(crate) fn write_residual_streams(&mut self, row: usize, streams: &[f32]) -> io::Result<()> {
        self.upload_activation(self.residual().streams(row), streams)
    }

    pub(crate) fn read_residual_output(
        &mut self,
        row: usize,
        output: &mut [f32],
    ) -> io::Result<()> {
        if output.len() != self.residual_width() {
            return Err(io::Error::other("invalid GPU residual output geometry"));
        }
        self.read_residual_output_rows(row, output)
    }

    pub(crate) fn read_residual_output_rows(
        &mut self,
        first: usize,
        output: &mut [f32],
    ) -> io::Result<()> {
        let width = self.residual_width();
        let rows = output.len() / width;
        if rows == 0
            || !output.len().is_multiple_of(width)
            || rows > self.residual_rows().saturating_sub(first)
        {
            return Err(io::Error::other("invalid GPU residual output geometry"));
        }
        let width = u32::try_from(width).map_err(io::Error::other)?;
        let state = self.residual();
        let (streams, weights, scratch) = (
            state.streams(first),
            state.coefficients(first, 1),
            state.hidden(first),
        );
        self.launch(
            "combine GPU residual streams for the output head",
            |_| unsafe { ds_gpu_collapse_residual(streams, weights, scratch, width, rows as u32) },
        )?;
        self.download_bytes(
            self.residual_hidden(first),
            output.as_mut_ptr().cast(),
            size_of_val(output),
        )
    }

    pub(super) fn residual_width(&self) -> usize {
        self.residual().width
    }

    pub(super) fn residual_hidden(&self, row: usize) -> *mut c_void {
        self.residual().hidden(row)
    }

    pub(crate) fn read_residual_hidden(
        &mut self,
        row: usize,
        hidden: &mut [f32],
    ) -> io::Result<()> {
        self.download_bytes(
            self.residual_hidden(row),
            hidden.as_mut_ptr().cast(),
            size_of_val(hidden),
        )
    }

    #[cfg(test)]
    pub(crate) fn prepare_residual(
        &mut self,
        row: usize,
        part: usize,
        norm_epsilon: f32,
        mix_epsilon: f32,
    ) -> io::Result<()> {
        self.prepare_residuals(row..row + 1, part, norm_epsilon, mix_epsilon)
    }

    pub(crate) fn prepare_residuals(
        &mut self,
        rows: Range<usize>,
        part: usize,
        norm_epsilon: f32,
        mix_epsilon: f32,
    ) -> io::Result<()> {
        let state = self.residual();
        if rows.is_empty() || rows.end > state.rows {
            return Err(io::Error::other("invalid GPU residual rows"));
        }
        let width = state.width;
        let projection = state.projections[part];
        let scores = state.scores.address;
        let parameters = state
            .parameters
            .at(part * (width + COEFFICIENTS + SCALES) * size_of::<f32>());
        let columns = STREAMS * width;
        let step = if projection.kind == TensorType::Bf16
            && !self.uses_wave32(projection.kind, columns as u32, COEFFICIENTS as u32)
        {
            rows.len()
        } else {
            1
        };
        let count = rows.len();
        for row in rows.step_by(step) {
            let state = self.residual();
            let streams = state.streams(row);
            let hidden = state.hidden(row);
            // Attention and FFN alternate between the two coefficient buffers.
            let previous = state.coefficients(row, part ^ 1);
            let coefficients = state.coefficients(row, part);
            #[cfg(feature = "hip")]
            if (2..=6).contains(&step)
                && width == 5120
                && projection.weights.cast::<u16>().is_aligned()
                && state.scores.bytes >= state.rows * (COEFFICIENTS + 2) * size_of::<f32>()
            {
                let arrivals = state.arrivals();
                self.launch("project and prepare GPU residuals", |_| unsafe {
                    ds_gpu_project_and_prepare_residual(
                        projection.weights,
                        streams,
                        previous,
                        parameters,
                        scores,
                        arrivals,
                        hidden,
                        coefficients,
                        step as u32,
                        norm_epsilon,
                        mix_epsilon,
                    )
                })?;
                continue;
            }
            if step > 1 {
                self.launch("project GPU residual rows", |_| unsafe {
                    ds_gpu_batched_bf16_matvec(
                        projection.weights,
                        streams,
                        scores,
                        COEFFICIENTS as u32,
                        columns as u32,
                        step as u32,
                    )
                })?;
            } else {
                self.matvec(
                    projection.kind,
                    projection.weights,
                    streams,
                    scores,
                    (columns, COEFFICIENTS, false),
                )?;
            }
            self.launch("prepare GPU residuals", |_| unsafe {
                ds_gpu_prepare_residual(
                    streams,
                    previous,
                    parameters,
                    scores,
                    hidden,
                    coefficients,
                    width as u32,
                    step as u32,
                    norm_epsilon,
                    mix_epsilon,
                )
            })?;
        }
        if let Some(profile) = &mut self.profile {
            profile.stats.resident_weight_calls += count as u64;
            profile.stats.resident_weight_bytes += count * projection.bytes;
            if projection.kind == TensorType::Bf16 {
                profile.stats.bf16_weight_projections += count as u64;
            }
        }
        Ok(())
    }

    #[cfg(feature = "hip")]
    pub(super) fn expand_routes(
        &mut self,
        part: usize,
        parts: *const c_void,
        rows: usize,
        routes: usize,
        active: u64,
    ) -> io::Result<()> {
        unsafe extern "C" {
            fn ds_gpu_expand_routes(
                streams: *mut c_void,
                parts: *const c_void,
                coefficients: *const c_void,
                width: u32,
                rows: u32,
                routes: u32,
                active: u64,
            ) -> i32;
        }
        let state = self.residual();
        let (dst, coef, width) = (state.streams(0), state.coefficients(0, part), state.width);
        self.launch("reduce expert routes and expand residual", |_| unsafe {
            ds_gpu_expand_routes(
                dst,
                parts,
                coef,
                width as u32,
                rows as u32,
                routes as u32,
                active,
            )
        })
    }

    pub(super) fn expand_residual(
        &mut self,
        row: usize,
        rows: usize,
        part: usize,
        update: *const c_void,
    ) -> io::Result<()> {
        self.expand_residual_rows(row, rows, part, update, rows >= 32)
    }

    // Arithmetic depends on the parent batch, not the number of rows
    // remaining in a partial attention tile.
    pub(super) fn expand_residual_rows(
        &mut self,
        row: usize,
        rows: usize,
        part: usize,
        update: *const c_void,
        ordered: bool,
    ) -> io::Result<()> {
        let state = self.residual();
        let streams = state.streams(row);
        let coefficients = state.coefficients(row, part);
        let width = state.width as u32;
        self.launch("expand GPU residual", |_| unsafe {
            ds_gpu_expand_residual(streams, update, coefficients, width, rows as u32, ordered)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires GB10"]
    fn engram_reuses_keys_but_computes_independent_gates() -> io::Result<()> {
        const D: usize = 5120;
        const EPS: f32 = 1e-20;
        let map = [1u32, 0, 1];
        let values = |n: usize, stride: usize| {
            (0..n)
                .map(|i| ((i * stride % 503) as f32 - 251.0) / 256.0)
                .collect::<Vec<_>>()
        };
        let streams = values(map.len() * STREAMS * D, 43);
        let keys = values(2 * (STREAMS + 1) * D, 31);
        let weights = values(STREAMS * D, 73);
        let mut gpu = PackedMatvec::new(4, D, streams.len())?;
        let mut copy = |values: &[f32]| -> io::Result<Buffer> {
            let b = Buffer::new(size_of_val(values))?;
            gpu.upload_activation(b.address, values)?;
            Ok(b)
        };
        let x = copy(&streams)?;
        let k = copy(&keys)?;
        let w = copy(&weights)?;
        let ids = Buffer::new(size_of_val(&map))?;
        gpu.upload_values(ids.address, &map)?;
        gpu.launch("test Engram gate", |_| unsafe {
            ds_cuda_engram_gate(
                x.address,
                k.address,
                w.address,
                ids.address,
                D as u32,
                map.len() as u32,
                EPS,
            )
        })?;
        let mut result = vec![0f32; streams.len()];
        gpu.download_bytes(x.address, result.as_mut_ptr().cast(), x.bytes)?;
        for (i, row) in streams.chunks_exact(D).enumerate() {
            let start = map[i / STREAMS] as usize * (STREAMS + 1) * D;
            let off = (i % STREAMS) * D;
            let key = &keys[start + off..start + off + D];
            let inv = |v: &[f32]| {
                (v.iter().map(|x| x * x).sum::<f32>() / D as f32 + EPS)
                    .sqrt()
                    .recip()
            };
            let dot = (0..D)
                .map(|j| row[j] * weights[off + j] * key[j])
                .sum::<f32>();
            let v = dot * inv(row) * inv(key) / (D as f32).sqrt();
            let gate = (1. + (-v.abs().max(1e-6).sqrt().copysign(v)).exp()).recip();
            for j in 0..D {
                let expected = row[j] + gate * keys[start + STREAMS * D + j];
                assert!((result[i * D + j] - expected).abs() < 1e-5);
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires the configured GPU"]
    fn gpu_residual_batch_matches_individual_rows_bitwise() -> io::Result<()> {
        const WIDTH: usize = 5120;
        const ROWS: usize = 32;
        let columns = STREAMS * WIDTH;
        let weights: Vec<u16> = (0..COEFFICIENTS * columns)
            .map(|i| ((((i * 17 % 251) as f32 - 125.0) / 8192.0).to_bits() >> 16) as u16)
            .collect();
        let weights_bytes = size_of_val(weights.as_slice());
        let device_weights = Buffer::new(weights_bytes)?;
        super::super::check("upload test residual weights", unsafe {
            super::super::ds_gpu_upload(
                device_weights.address,
                weights.as_ptr().cast(),
                weights_bytes,
            )
        })?;
        let projection = ResidentProjection {
            kind: TensorType::Bf16,
            weights: device_weights.address,
            bytes: weights_bytes,
            rows: COEFFICIENTS,
        };
        let buffer = |values: usize| Buffer::new(values * size_of::<f32>());
        let mut gpu = PackedMatvec::new(4, columns, WIDTH)?;
        gpu.residual = Some(DeviceResidual {
            width: WIDTH,
            rows: ROWS,
            projections: vec![projection; 2],
            parameters: buffer(2 * (WIDTH + COEFFICIENTS + SCALES))?,
            streams: buffer(ROWS * columns)?,
            hidden: buffer(ROWS * WIDTH)?,
            scores: gpu.residual_scores(ROWS, WIDTH)?,
            coefficients: buffer(2 * ROWS * COEFFICIENTS)?,
            removed_directions: None,
        });
        let parameters: Vec<f32> = (0..2 * (WIDTH + COEFFICIENTS + SCALES))
            .map(|i| (i % 41) as f32 * 0.03125)
            .collect();
        gpu.upload_activation(gpu.residual().parameters.address, &parameters)?;

        #[cfg(feature = "hip")]
        for (rows, routes, mask) in [
            (1, 7, 0x7f_u64),
            (4, 7, 0x039f7a7),
            (8, 8, 0x8181818181818181),
        ] {
            let values: Vec<_> = (0..rows * routes * WIDTH)
                .map(|i| {
                    if mask & (1 << (i / WIDTH)) == 0 {
                        f32::NAN
                    } else {
                        ((i * 101 % 499) as f32 - 249.) / 13.
                    }
                })
                .collect();
            let parts = buffer(values.len())?;
            gpu.upload_activation(parts.address, &values)?;
            let mut delta = vec![0f32; rows * WIDTH];
            for (slot, v) in values.chunks_exact(WIDTH).enumerate() {
                let start = slot / routes * WIDTH;
                for (x, &y) in delta[start..start + WIDTH].iter_mut().zip(v) {
                    *x += if y.is_nan() { 0. } else { y };
                }
            }
            let updates = buffer(delta.len())?;
            gpu.upload_activation(updates.address, &delta)?;
            let streams: Vec<_> = (0..rows * columns).map(|i| (i % 29) as f32 / 11.).collect();
            gpu.write_residual_streams(0, &streams)?;
            gpu.prepare_residuals(0..rows, 1, 1e-6, 1e-6)?;
            gpu.expand_residual(0, rows, 1, updates.address)?;
            let mut expected = vec![0.; streams.len()];
            gpu.read_residual_streams(0, &mut expected)?;
            gpu.write_residual_streams(0, &streams)?;
            gpu.expand_routes(1, parts.address, rows, routes, mask)?;
            let mut actual = vec![0.; streams.len()];
            gpu.read_residual_streams(0, &mut actual)?;
            assert!(
                actual
                    .iter()
                    .zip(expected)
                    .all(|(x, y)| x.is_finite() && x.to_bits() == y.to_bits())
            );
        }

        let run = |gpu: &mut PackedMatvec, batch: usize| -> io::Result<Vec<u32>> {
            for row in 0..ROWS {
                let streams: Vec<f32> = (0..columns)
                    .map(|i| (((i * 23 + row * 37) % 107) as f32 - 53.0) / 32.0)
                    .collect();
                gpu.start_residual(row, &streams, &[0.25, 0.5, -0.25, 0.75])?;
            }
            let mut bits = Vec::new();
            let mut hidden = vec![0.0; WIDTH];
            let mut coefficients = [0.0f32; COEFFICIENTS];
            for part in 0..2 {
                if batch > 1 {
                    for start in (1..ROWS).step_by(batch) {
                        gpu.prepare_residuals(start..(start + batch).min(ROWS), part, 1e-6, 1e-6)?;
                    }
                } else {
                    for row in 1..ROWS {
                        gpu.prepare_residual(row, part, 1e-6, 1e-6)?;
                    }
                }
                for row in 1..ROWS {
                    gpu.read_residual_hidden(row, &mut hidden)?;
                    gpu.download_bytes(
                        gpu.residual().coefficients(row, part),
                        coefficients.as_mut_ptr().cast(),
                        size_of_val(&coefficients),
                    )?;
                    bits.extend(
                        hidden
                            .iter()
                            .chain(&coefficients)
                            .map(|value| value.to_bits()),
                    );
                }
            }
            Ok(bits)
        };
        {
            {
                let embeddings: Vec<_> = (0..ROWS * WIDTH).map(|i| i as f32 * -0.125).collect();
                gpu.upload_activation(gpu.residual().hidden.address, &embeddings)?;
                gpu.expand_embeddings(ROWS)?;
                let mut actual = vec![0.; columns];
                for (row, src) in embeddings.chunks_exact(WIDTH).enumerate() {
                    gpu.read_residual_streams(row, &mut actual)?;
                    assert!(actual.chunks_exact(WIDTH).all(|s| s == src));
                    let mut pre = [0f32; STREAMS];
                    gpu.download_bytes(
                        gpu.residual().coefficients(row, 1),
                        pre.as_mut_ptr().cast(),
                        size_of_val(&pre),
                    )?;
                    assert_eq!(pre, [1., 0., 0., 0.]);
                }
            }
            // Non-power-of-two inputs distinguish a sequential sum of squares
            // from the tree reduction in the normal decode kernel.
            let pre = [0.231f32, 0.45, -0.29, 0.711];
            let mut expected = Vec::new();
            let mut sums = Vec::new();
            for row in 0..ROWS {
                let streams: Vec<f32> = (0..columns)
                    .map(|i| (((i * 23 + row * 37) % 107) as f32 - 53.0) / 31.1)
                    .collect();
                gpu.start_residual(row, &streams, &pre)?;
                let collapsed: Vec<f32> = (0..WIDTH)
                    .map(|i| (0..4).fold(0.0, |s, k| s + streams[k * WIDTH + i] * pre[k]))
                    .collect();
                let sum = |x: &[f32]| x.iter().map(|v| v * v).sum::<f32>();
                sums.push((sum(&streams), sum(&collapsed)));
                let inv = (sum(&collapsed) / WIDTH as f32 + 1e-6).sqrt().recip();
                expected.extend(
                    collapsed
                        .iter()
                        .zip(&parameters)
                        .map(|(x, w)| (x * (w * inv)).to_bits()),
                );
            }
            let mut stats = [[0.; 26]; ROWS];
            gpu.ordered_mix(0, &mut stats, |stats| {
                for (entry, (streams, hidden)) in stats.iter_mut().zip(sums.iter().copied()) {
                    assert_eq!(entry[24].to_bits(), streams.to_bits());
                    assert_eq!(entry[25].to_bits(), hidden.to_bits());
                    entry[25] = (hidden / WIDTH as f32 + 1e-6).sqrt().recip();
                }
            })?;
            let mut actual = vec![0.; WIDTH * ROWS];
            gpu.read_residual_hidden(0, &mut actual)?;
            assert!(actual.iter().map(|x| x.to_bits()).eq(expected));
            let hidden = gpu.residual_hidden(0);
            gpu.expand_residual_rows(0, 24, 0, hidden, true)?;
            let tail = gpu.residual_hidden(24);
            gpu.expand_residual_rows(24, ROWS - 24, 0, tail, true)?;
            let mut expanded = vec![0.; columns];
            for (row, mix) in stats.iter().enumerate() {
                gpu.read_residual_streams(row, &mut expanded)?;
                for (i, value) in expanded.iter().enumerate() {
                    let dst = i / WIDTH;
                    let mut x = actual[row * WIDTH + i % WIDTH] * mix[4 + dst];
                    for src in 0..STREAMS {
                        let j = src * WIDTH + i % WIDTH;
                        let original = (((j * 23 + row * 37) % 107) as f32 - 53.0) / 31.1;
                        x += original * mix[8 + src * STREAMS + dst];
                    }
                    assert_eq!(value.to_bits(), x.to_bits(), "row {row}, feature {i}");
                }
            }
        }
        let individual = run(&mut gpu, 1)?;
        for batch in [ROWS, 2, 3, 4, 5, 6, 2] {
            let actual = run(&mut gpu, batch)?;
            for (index, (left, right)) in individual.iter().zip(actual.iter()).enumerate() {
                assert_eq!(
                    left, right,
                    "batch {batch}, residual output element {index}"
                );
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires the configured GPU"]
    fn gpu_projection_edits_only_the_selected_rows_bitwise() -> io::Result<()> {
        const WIDTH: usize = 5123;
        const ROWS: usize = 3;
        const STRIDE: usize = 3 * WIDTH;
        const STRENGTH: f32 = 0.3125;
        let input: Vec<f32> = (0..ROWS * STRIDE)
            .map(|i| ((i * 127 % 1021) as f32 - 510.0) / 257.0)
            .collect();
        let mut gpu = PackedMatvec::new(4, WIDTH, input.len())?;
        let output = gpu.output.address;
        for rank in 1..=4 {
            let basis: Vec<f32> = (0..WIDTH * rank)
                .map(|i| ((i * 811 % 1753) as f32 - 876.0) / 2257.0)
                .collect();
            let device_basis = Buffer::new(size_of_val(basis.as_slice()))?;
            gpu.upload_activation(device_basis.address, &basis)?;
            gpu.upload_activation(output, &input)?;
            gpu.launch("apply test projection subtraction", |_| unsafe {
                ds_gpu_remove_projection_directions(
                    output,
                    device_basis.address,
                    WIDTH as u32,
                    STRIDE as u32,
                    ROWS as u32,
                    rank as u32,
                    STRENGTH,
                )
            })?;
            let mut actual = vec![0.0; input.len()];
            gpu.download(&mut actual)?;
            let mut expected = input.clone();
            for block in expected.chunks_exact_mut(STRIDE) {
                let values = &mut block[..WIDTH];
                let mut coefficients = [0.0; 4];
                for (&value, direction) in values.iter().zip(basis.chunks_exact(rank)) {
                    for (coef, &q) in coefficients.iter_mut().zip(direction) {
                        *coef += q * value;
                    }
                }
                for (value, direction) in values.iter_mut().zip(basis.chunks_exact(rank)) {
                    let component = direction
                        .iter()
                        .zip(coefficients)
                        .map(|(&q, c)| q * c)
                        .sum::<f32>();
                    *value -= STRENGTH * component;
                }
            }
            for (i, (a, b)) in actual.into_iter().zip(expected).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "direction rank {rank}, element {i}"
                );
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires the configured GPU"]
    fn gpu_output_residual_keeps_fp32_accumulation_order() -> io::Result<()> {
        const WIDTH: usize = 1031;
        let row_bytes = WIDTH * size_of::<f32>();
        let mut gpu = PackedMatvec::new(4, WIDTH, WIDTH)?;
        gpu.residual = Some(DeviceResidual {
            width: WIDTH,
            rows: 2,
            projections: Vec::new(),
            parameters: Buffer::new(4)?,
            streams: Buffer::new(2 * STREAMS * row_bytes)?,
            hidden: Buffer::new(2 * row_bytes)?,
            scores: Buffer::new(4)?,
            coefficients: Buffer::new(4 * COEFFICIENTS * size_of::<f32>())?,
            removed_directions: None,
        });
        let mut streams = (0..STREAMS * WIDTH)
            .map(|i| ((i * 97 % 333) as f32 - 166.0) / 101.0)
            .collect::<Vec<_>>();
        let weights = [-0.11, 0.43, 0.996, -0.055];
        for (index, weight) in weights.iter().enumerate() {
            streams[index * WIDTH] = if *weight < 0.0 { 0.0 } else { -0.0 };
        }
        gpu.start_residual(0, &vec![0.0; STREAMS * WIDTH], &[1.0; STREAMS])?;
        gpu.start_residual(1, &streams, &weights)?;
        let mut output = vec![0.0; WIDTH];
        gpu.read_residual_output(1, &mut output)?;
        let mut both = vec![f32::NAN; 2 * WIDTH];
        gpu.read_residual_means(0, &mut both)?;
        assert!(both[..WIDTH].iter().all(|x| *x == 0.));
        for (i, x) in both[WIDTH..].iter().enumerate() {
            let expected = 0.25
                * (streams[i]
                    + streams[i + WIDTH]
                    + streams[i + 2 * WIDTH]
                    + streams[i + 3 * WIDTH]);
            assert_eq!(x.to_bits(), expected.to_bits());
        }
        assert!(gpu.read_residual_means(1, &mut both).is_err());
        gpu.read_residual_output_rows(0, &mut both)?;
        assert!(both[..WIDTH].iter().all(|value| value.to_bits() == 0));
        assert!(gpu.read_residual_output_rows(1, &mut both).is_err());
        for (i, (&actual, &paired)) in output.iter().zip(&both[WIDTH..]).enumerate() {
            assert_eq!(actual.to_bits(), paired.to_bits());
            let expected =
                (0..STREAMS).fold(0.0, |value, s| value + streams[s * WIDTH + i] * weights[s]);
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "residual position {i}"
            );
        }
        Ok(())
    }
}

unsafe extern "C" {
    fn ds_gpu_start_embedding_streams(
        hidden: *const c_void,
        streams: *mut c_void,
        coefficients: *mut c_void,
        width: u32,
        rows: u32,
    ) -> i32;
    fn ds_gpu_ordered_mix(
        streams: *const c_void,
        previous: *const c_void,
        scores: *const c_void,
        hidden: *mut c_void,
        stats: *mut c_void,
        width: u32,
        rows: u32,
    ) -> i32;
    fn ds_gpu_apply_ordered_mix(
        hidden: *mut c_void,
        norm: *const c_void,
        mix: *const c_void,
        coefficients: *mut c_void,
        width: u32,
        rows: u32,
    ) -> i32;
}

impl PackedMatvec {
    pub(crate) fn start_embedding_batch(
        &mut self,
        model: &Gguf,
        table: &str,
        tokens: &[u32],
    ) -> io::Result<()> {
        let tensor = model.tensor(table)?;
        let width = self.residual_width();
        if tensor.dimensions[0] != width as u64
            || tokens.is_empty()
            || tokens.len() > self.residual_rows()
        {
            return Err(io::Error::other("invalid residual embedding batch"));
        }
        // The stream storage is unused until unpack finishes on this stream.
        let state = self.residual();
        state.streams.require(
            "packed embeddings",
            super::matrix_bytes(tensor, width, tokens.len())?,
        )?;
        let scratch = state.streams.address;
        let hidden = state.hidden.address;
        for (batch, chunk) in tokens.chunks(256).enumerate() {
            let indices: Vec<_> = chunk.iter().map(|&t| u64::from(t)).collect();
            self.gather_input(
                model,
                table,
                &indices,
                scratch,
                hidden.wrapping_add(batch * 256 * width * size_of::<f32>()),
            )?;
        }
        self.expand_embeddings(tokens.len())
    }

    fn expand_embeddings(&mut self, rows: usize) -> io::Result<()> {
        self.launch("start residual streams from embeddings", |gpu| unsafe {
            let s = gpu.residual();
            ds_gpu_start_embedding_streams(
                s.hidden.address,
                s.streams.address,
                s.coefficients(0, 1),
                s.width as u32,
                rows as u32,
            )
        })
    }

    #[cfg(test)]
    pub(super) fn test_residual_input(&mut self, input: &[f32], width: usize) -> io::Result<()> {
        let rows = input.len() / width;
        assert_eq!(input.len(), rows * width);
        self.residual = Some(DeviceResidual {
            width,
            rows,
            projections: vec![],
            parameters: Buffer::new(4)?,
            streams: Buffer::new(rows * width * STREAMS * 4)?,
            hidden: Buffer::new(size_of_val(input))?,
            scores: Buffer::new(rows * COEFFICIENTS * 4)?,
            coefficients: Buffer::new(rows * 2 * COEFFICIENTS * 4)?,
            removed_directions: None,
        });
        self.upload_activation(self.residual_hidden(0), input)
    }

    // The previous sublayer has consumed the MoE output by the time
    // the next ordered sum is enqueued on the same stream.
    fn mix_scratch(&self) -> &Buffer {
        self.prefill
            .as_ref()
            .map_or(&self.output, |p| p.mix_scratch())
    }

    pub(crate) fn supports_ordered_mix(&self, rows: usize) -> bool {
        self.residual.as_ref().is_some_and(|s| {
            rows <= s.rows
                && s.width.is_multiple_of(1024)
                && s.projections.iter().all(|p| p.kind == TensorType::Bf16)
                && self.mix_scratch().bytes >= rows * 26 * 4
        })
    }

    // Only 24 projection scores and two sums per row cross the bus. The
    // caller applies its original exp/sqrt and Sinkhorn implementation.
    pub(crate) fn ordered_mix(
        &mut self,
        part: usize,
        stats: &mut [[f32; 26]],
        mix: impl Fn(&mut [[f32; 26]]) + Sync,
    ) -> io::Result<()> {
        let rows = stats.len();
        if rows == 0 || !self.supports_ordered_mix(rows) {
            return Err(io::Error::other("invalid ordered residual geometry"));
        }
        let s = self.residual();
        let width = s.width;
        let projection = s.projections[part];
        let streams = s.streams.address;
        let previous = s.coefficients(0, part ^ 1);
        let coeff = s.coefficients(0, part);
        let hidden = s.hidden.address;
        let scores = s.scores.address;
        let temp = self.mix_scratch().address;
        let norm = s
            .parameters
            .at(part * (width + COEFFICIENTS + SCALES) * size_of::<f32>());
        self.launch("batched residual scores", |_| unsafe {
            ds_gpu_batched_bf16_matvec(
                projection.weights,
                streams,
                scores,
                COEFFICIENTS as u32,
                (width * STREAMS) as u32,
                rows as u32,
            )
        })?;
        self.launch("ordered residual sums", |_| unsafe {
            ds_gpu_ordered_mix(
                streams,
                previous,
                scores,
                hidden,
                temp,
                width as u32,
                rows as u32,
            )
        })?;
        self.download_bytes(temp, stats.as_mut_ptr().cast(), size_of_val(stats))?;
        // Each position has an independent Sinkhorn normalization. Keep
        // the same scalar operation order inside each position.
        if let Some(pool) = self.cpu_workers().filter(|_| rows >= 512) {
            use rayon::prelude::*;
            pool.install(|| stats.par_chunks_mut(128).for_each(&mix));
        } else {
            mix(stats);
        }
        self.upload_activation(temp, stats.as_flattened())?;
        self.launch("apply ordered residual coefficients", |_| unsafe {
            ds_gpu_apply_ordered_mix(hidden, norm, temp, coeff, width as u32, rows as u32)
        })
    }
}
