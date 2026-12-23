//! Full prompt routing. The expert gate and up workspaces are idle until
//! routing is complete. Reuse them for logits and one compact readback.
use super::*;
use crate::packed_gpu::{RouterChoice, ds_gpu_f32_matvec_batch};

unsafe extern "C" {
    fn ds_gpu_prompt_routes(
        logits: *const c_void,
        bias: *const c_void,
        choices: *mut c_void,
        shared: *mut c_void,
        count: u32,
        top: u32,
        tokens: u32,
    ) -> i32;
}

impl PackedMatvec {
    pub(crate) fn prompt_routes<const E: usize, const K: usize>(
        &mut self,
        model: &Gguf,
        (name, layer): (&str, usize),
        rows: usize,
        resolve: impl Fn(&[f32; E]) -> [RouterChoice; K],
    ) -> io::Result<Option<(Vec<[RouterChoice; K]>, [usize; E])>> {
        let (Some(router), Some(batch)) = (&self.router, &self.prefill) else {
            return Ok(None);
        };
        let info = model.tensor(name)?;
        let bf16 = cfg!(feature = "hip") && info.kind == TensorType::Bf16;
        if (!bf16 && info.kind != TensorType::F32) || batch.q8.is_none() || (bf16 && rows > 65535) {
            return Ok(None);
        }
        let width = batch.dim;
        if rows > batch.tokens
            || rows > self.residual_rows()
            || self.residual_width() != width
            || router.top != K
            || batch.routes != K + 1
            || rows < 128
        {
            return Err(io::Error::other("invalid prompt routing geometry"));
        }
        let bytes = matrix_bytes(info, width, E)?;
        router
            .bias
            .require("prompt router bias", (layer + 1) * E * 4)?;
        let bias = router.bias.at(layer * E * 4);
        let input = self.residual_hidden(0);
        let logits = batch.gate.address;
        batch.gate.require("prompt logits", rows * E * 4)?;
        let packed = batch.up.address;
        let shared = batch.slots.address;
        // Reserve space for an all-tie batch but only transfer the used tail.
        batch
            .up
            .require("prompt routing", (rows * (2 * K + E) + E + 1) * 4)?;
        let weights = self.weight_address(model, name, 0, bytes, info.row_bytes, false)?;
        self.launch("project prompt router", |_| unsafe {
            if bf16 {
                return crate::packed_gpu::ds_gpu_batched_bf16_matvec(
                    weights,
                    input,
                    logits,
                    E as u32,
                    width as u32,
                    rows as u32,
                );
            }
            ds_gpu_f32_matvec_batch(weights, input, logits, width as u32, E as u32, rows as u32)
        })?;
        self.launch("group prompt routes", |_| unsafe {
            ds_gpu_prompt_routes(
                logits,
                bias,
                packed,
                shared,
                E as u32,
                K as u32,
                rows as u32,
            )
        })?;
        self.read_prompt_routes(packed, rows, resolve).map(Some)
    }

    fn read_prompt_routes<const E: usize, const K: usize>(
        &mut self,
        packed: *const c_void,
        rows: usize,
        resolve: impl Fn(&[f32; E]) -> [RouterChoice; K],
    ) -> io::Result<(Vec<[RouterChoice; K]>, [usize; E])> {
        // Include the first few near ties in the same copy as the choices.
        // A second copy only fetches the excess, never the entire logit matrix.
        let header = 2 * rows * K + E + 1;
        let words = header + rows.div_ceil(64) * E;
        let mut data = vec![0u32; words];
        self.download_bytes(packed, data.as_mut_ptr().cast(), words * 4)?;
        let ties = data[header - 1] as usize;
        if ties > rows {
            return Err(io::Error::other("invalid prompt tie count"));
        }
        let total = header + ties * E;
        if total > words {
            data.resize(total, 0);
            self.download_bytes(
                packed.wrapping_byte_add(words * 4),
                data[words..].as_mut_ptr().cast(),
                (total - words) * 4,
            )?;
        }
        let (choices, rest) = data.split_at(rows * K * 2);
        let mut counts = std::array::from_fn(|i| rest[i] as usize);
        if let Some(p) = &mut self.profile {
            p.stats.gpu_router_calls += rows as u64;
            p.stats.gpu_router_fallbacks += ties as u64;
        }
        let mut result = Vec::with_capacity(rows);
        for pair in choices.chunks_exact(K * 2) {
            let choice = if pair[0] == u32::MAX {
                let idx = f32::from_bits(pair[1]) as usize;
                if idx >= ties {
                    return Err(io::Error::other("invalid prompt tie index"));
                }
                let values = &rest[E + 1 + idx * E..];
                let picked = resolve(&std::array::from_fn(|i| f32::from_bits(values[i])));
                for c in picked {
                    counts[c.id as usize] += 1;
                }
                picked
            } else {
                std::array::from_fn(|i| RouterChoice {
                    id: pair[i * 2],
                    logit: f32::from_bits(pair[i * 2 + 1]),
                })
            };
            result.push(choice);
        }
        Ok((result, counts))
    }

    // The shared group always uses every token, independently of top-K.
    // Submit it before CPU normalization and stable scattering of the rest.
    pub(crate) fn start_prompt_shared(
        &mut self,
        model: &Gguf,
        shared: &Expert<'_>,
        rows: usize,
        strength: f32,
        sparse: bool,
    ) -> io::Result<()> {
        #[cfg(feature = "hip")]
        self.resize_loan(rows)?;
        let b = self.prefill.as_ref().unwrap();
        let buffers = b.work_buffers(self.residual_hidden(0));
        let stride = b.routes * b.dim;
        if sparse {
            let bytes = rows * stride * size_of::<f32>();
            b.contributions.require("sparse prefill", bytes)?;
            check("clear sparse prefill", unsafe {
                super::ds_gpu_zero(buffers.contributions, bytes)
            })?;
        }
        let [input, _] = buffers.q8.unwrap();
        self.pack_expert_q8(buffers.input, input, buffers.dim, rows as u32)?;
        self.run_prefill_expert(model, shared, buffers, rows, rows, 0.)?;
        self.remove_residual_directions(buffers.contributions, rows, stride, strength)
    }
}

#[test]
#[ignore = "requires the configured GPU"]
fn prompt_routes_resolve_ties_once_and_keep_shared_slots() -> io::Result<()> {
    use crate::packed_gpu::ds_gpu_download;
    const E: usize = 384;
    const K: usize = 6;
    const N: usize = 515;
    let mut gpu = PackedMatvec::new(4, 4, 4)?;
    let logits = Buffer::new(N * E * 4)?;
    let bias = Buffer::new(E * 4)?;
    let slots = Buffer::new(N * size_of::<PrefillUse>())?;
    let packed = Buffer::new((N * (2 * K + E) + E + 1) * 4)?;
    gpu.upload_activation(bias.address, &[0f32; E])?;
    for period in [100, 7, 1] {
        let mut x = vec![-10f32; N * E];
        let mut expected = [0usize; E];
        for row in 0..N {
            if row % period == 0 {
                x[row * E..][..E].fill(row as f32);
            }
            for i in 0..K {
                let id = (row + i) % E;
                if row % period != 0 {
                    x[row * E + id] = (10 - i) as f32;
                }
                expected[id] += 1;
            }
        }
        gpu.upload_activation(logits.address, &x)?;
        check("route test", unsafe {
            ds_gpu_prompt_routes(
                logits.address,
                bias.address,
                packed.address,
                slots.address,
                E as u32,
                K as u32,
                N as u32,
            )
        })?;
        let (choices, counts) = gpu.read_prompt_routes::<E, K>(packed.address, N, |values| {
            let row = values[0] as usize;
            assert_eq!(row % period, 0);
            assert!(values.iter().all(|&v| v == row as f32));
            std::array::from_fn(|i| RouterChoice {
                id: ((row + i) % E) as u32,
                logit: row as f32,
            })
        })?;
        assert_eq!(counts, expected);
        let mut shared = vec![
            PrefillUse {
                token: 0,
                slot: 0,
                scale: 0.
            };
            N
        ];
        check("read shared", unsafe {
            ds_gpu_download(shared.as_mut_ptr().cast(), slots.address, slots.bytes)
        })?;
        for (row, u) in shared.iter().enumerate() {
            assert_eq!(
                (u.token, u.slot, u.scale),
                (row as u32, (row * (K + 1)) as u32, 1.0)
            );
            for (i, c) in choices[row].iter().enumerate() {
                assert_eq!(c.id as usize, (row + i) % E);
                assert_eq!(c.logit, x[row * E + c.id as usize]);
            }
        }
    }
    Ok(())
}
