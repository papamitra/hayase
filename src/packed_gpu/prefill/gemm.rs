//! Choose once per quantization triple and logarithmic row bucket.
//! The first occurrence runs both paths on identical inputs, leaving MMQ's
//! output in place. The comparison includes expansion, activation and packing.
use super::*;
use crate::packed_gpu::{Event, ds_gpu_event_elapsed, ds_gpu_event_wait};
use std::collections::BTreeMap;

unsafe extern "C" {
    fn ds_gpu_expert_half(
        kind: u32,
        weights: *const c_void,
        temp: *mut c_void,
        x: *const c_void,
        out: *mut c_void,
        uses: *const c_void,
        rows: u32,
        cols: u32,
        tokens: u32,
        down: bool,
    ) -> i32;
}
pub(in crate::packed_gpu) struct Tuning {
    temp: Buffer,
    events: [Event; 2],
    decisions: BTreeMap<([TensorType; 3], u32), bool>,
}
impl Tuning {
    fn start(&self) -> io::Result<()> {
        self.events[0].record()
    }
    fn stop(&self) -> io::Result<f32> {
        let [a, b] = &self.events;
        b.record()?;
        let mut ms = 0.;
        unsafe {
            check("wait for expert calibration", ds_gpu_event_wait(b.0))?;
            check(
                "time expert calibration",
                ds_gpu_event_elapsed(&mut ms, a.0, b.0),
            )?;
        }
        Ok(ms)
    }
}
impl PackedMatvec {
    pub(crate) fn enable_auto_gemm(&mut self, dim: usize, width: usize) -> io::Result<()> {
        self.gemm = Some(Tuning {
            temp: Buffer::new(dim * width * 2)?,
            events: [Event::new()?, Event::new()?],
            decisions: BTreeMap::new(),
        });
        Ok(())
    }
    pub(super) fn tuned_expert(
        &mut self,
        model: &Gguf,
        expert: &Expert<'_>,
        slot: Claim,
        b: WorkBuffers,
        count: usize,
    ) -> io::Result<()> {
        let [g, u, d] = expert.sources;
        let kinds = [
            model.tensor(g.0)?.kind,
            model.tensor(u.0)?.kind,
            model.tensor(d.0)?.kind,
        ];
        let key = (kinds, count.ilog2());
        let tune = self.gemm.as_ref().unwrap();
        let decision = tune.decisions.get(&key).copied();
        if decision == Some(false)
            || !kinds
                .iter()
                .copied()
                .all(crate::packed_gpu::cpu_expert::supported)
            || !b.dim.is_multiple_of(256)
            || !b.width.is_multiple_of(256)
        {
            return self.run_prefill_matrices(model, expert.sources, Some(slot), b, count, None);
        }
        tune.temp
            .require("expert FP16 expansion", b.dim * b.width * 2)?;
        let temp = tune.temp.address;
        if decision.is_none() {
            tune.start()?;
        }
        let n = count as u32;
        for (i, kind) in kinds.into_iter().enumerate() {
            let (rows, cols, x, y) = match i {
                0 => (b.width, b.dim, b.input, b.gate),
                1 => (b.width, b.dim, b.input, b.up),
                _ => (b.dim, b.width, b.gate.cast_const(), b.contributions),
            };
            if slot.sizes[i] != matrix_bytes(model.tensor(expert.sources[i].0)?, cols, rows)? {
                return Err(io::Error::other("wrong cached matrix size"));
            }
            self.launch("FP16 expert GEMM", |_| unsafe {
                ds_gpu_expert_half(
                    kind as u32,
                    slot.addresses[i],
                    temp,
                    x,
                    y,
                    b.uses,
                    rows as u32,
                    cols as u32,
                    n,
                    i == 2,
                )
            })?;
            if i == 1 {
                self.launch("FP16 expert activation", |_| unsafe {
                    ds_gpu_prefill_activation(b.gate, b.up, b.uses, b.width as u32, n)
                })?;
            }
        }
        if decision == Some(true) {
            self.gemm_calls += 1;
            return Ok(());
        }
        let half_ms = self.gemm.as_ref().unwrap().stop()?;
        self.gemm.as_ref().unwrap().start()?;
        self.run_prefill_matrices(model, expert.sources, Some(slot), b, count, None)?;
        let tune = self.gemm.as_mut().unwrap();
        let mmq_ms = tune.stop()?;
        tune.decisions
            .insert(key, half_ms > 0. && half_ms < mmq_ms * 0.95);
        self.gemm_trials += 1;
        Ok(())
    }
}

#[test]
#[ignore = "requires gfx1201"]
fn matrix_expert_matches_host_iq_with_partial_tile() -> io::Result<()> {
    use crate::packed_gpu::{cpu_expert::dot, ds_gpu_download};
    use TensorType::*;
    const N: usize = 17;
    const K: usize = 256;
    let uses: Vec<_> = (0..N)
        .map(|i| PrefillUse {
            token: (N - 1 - i) as u32,
            slot: ((i + 3) % N) as u32,
            scale: 1.,
        })
        .collect();
    let x: Vec<_> = (0..K * N)
        .map(|i| ((i * 37 + i / K * 5) % 19) as f32 - 9.)
        .collect();
    let upload = |ptr: *const c_void, size| -> io::Result<Buffer> {
        let b = Buffer::new(size)?;
        check("upload", unsafe { ds_gpu_upload(b.address, ptr, size) })?;
        Ok(b)
    };
    let input = upload(x.as_ptr().cast(), K * N * 4)?;
    let map = upload(uses.as_ptr().cast(), N * size_of::<PrefillUse>())?;
    let scratch = Buffer::new(K * K * 2)?;
    let output = Buffer::new(N * K * 4)?;
    for kind in [Iq2Xxs, Iq2Xs, Iq3Xxs, Iq1S, Iq2S] {
        let stride = kind.block().1 as usize;
        let mut weights: Vec<u8> = (0..stride * K).map(|i| (i * 79 + i / 53) as u8).collect();
        for b in weights.chunks_exact_mut(stride) {
            b[..2].copy_from_slice(&0x2400u16.to_le_bytes());
        }
        let w = upload(weights.as_ptr().cast(), weights.len())?;
        for down in [true, false] {
            let mut result = vec![0f32; K * N];
            unsafe {
                check(
                    "test GEMM",
                    ds_gpu_expert_half(
                        kind as u32,
                        w.address,
                        scratch.address,
                        input.address,
                        output.address,
                        map.address,
                        K as u32,
                        K as u32,
                        N as u32,
                        down,
                    ),
                )?;
                check(
                    "read GEMM",
                    ds_gpu_download(result.as_mut_ptr().cast(), output.address, N * K * 4),
                )?;
            }
            for (i, u) in uses.iter().enumerate() {
                let row = if down { i } else { u.token as usize };
                let dst = if down { u.slot as usize } else { i };
                for (j, b) in weights.chunks_exact(stride).enumerate() {
                    let reference = dot(kind, b, &x[row * K..(row + 1) * K]);
                    assert!(
                        (reference - result[dst * K + j]).abs() < 0.0001,
                        "{kind:?} at {i},{j}"
                    );
                }
            }
        }
    }
    Ok(())
}
