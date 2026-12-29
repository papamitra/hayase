//! Independent shared-expert evaluation during HIP verification.
use super::super::{Event, ds_gpu_stream_sync, ds_gpu_wait_for_weight_copy, pipeline::CopyStream};
use super::{Buffer, Expert, Gguf, PackedMatvec, TensorType, WorkBuffers, check};
use std::{ffi::c_void, io};

unsafe extern "C" {
    fn ds_gpu_shared_window(
        stream: *mut c_void,
        ready: *mut c_void,
        done: *mut c_void,
        gate: *const c_void,
        up: *const c_void,
        down: *const c_void,
        input: *const c_void,
        hidden: *mut c_void,
        output: *mut c_void,
        uses: *const c_void,
        width: u32,
        dim: u32,
        n: u32,
        kind: u32,
    ) -> i32;
}

pub(super) struct Worker {
    stream: CopyStream,
    ready: Event,
    done: Event,
    hidden: Buffer,
}

impl Worker {
    pub(super) fn new(width: usize) -> io::Result<Self> {
        // Four FP32 rows followed by their packed Q8_1 blocks.
        Ok(Self {
            stream: CopyStream::new()?,
            ready: Event::new()?,
            done: Event::new()?,
            hidden: Buffer::new(4 * (width * size_of::<f32>() + width / 32 * 36))?,
        })
    }
    pub(super) fn bytes(&self) -> usize {
        self.hidden.bytes
    }
}

// On early returns drain the independent stream before a caller can reuse
// the input, route table or contributions. Normal completion is GPU-only.
pub(super) struct Pending {
    stream: *mut c_void,
    done: *mut c_void,
}
impl Pending {
    pub(super) fn join(mut self) -> io::Result<()> {
        check("join shared expert", unsafe {
            ds_gpu_wait_for_weight_copy(self.done)
        })?;
        self.stream = std::ptr::null_mut();
        Ok(())
    }
}
impl Drop for Pending {
    fn drop(&mut self) {
        if !self.stream.is_null() {
            unsafe {
                let _ = ds_gpu_stream_sync(self.stream);
            }
        }
    }
}

impl PackedMatvec {
    pub(super) fn start_shared_window(
        &self,
        model: &Gguf,
        expert: &Expert<'_>,
        b: WorkBuffers,
        n: usize,
    ) -> io::Result<Option<Pending>> {
        // Detailed per-kernel events are recorded on the default stream.
        if self.profile.is_some() || !self.fused_expert_gate_up || !(2..=4).contains(&n) {
            return Ok(None);
        }
        let (Some(resident), Some(worker)) = (
            &self.resident,
            self.prefill.as_ref().and_then(|p| p.worker.as_ref()),
        ) else {
            return Ok(None);
        };
        let kind = model.tensor(expert.sources[0].0)?.kind;
        let input = match kind {
            TensorType::Q8_0 if !self.legacy_expert_q8 => {
                let Some([packed, _]) = b.q8 else {
                    return Ok(None);
                };
                packed.cast_const()
            }
            TensorType::Q5K if self.uses_wave32(kind, b.width as u32, b.dim as u32) => b.input,
            _ => return Ok(None),
        };
        let mut weights = [std::ptr::null(); 3];
        for (i, (name, row)) in expert.sources.into_iter().enumerate() {
            let (cols, rows) = if i == 2 {
                (b.width, b.dim)
            } else {
                (b.dim, b.width)
            };
            let Some(m) = Self::resident_projection(resident, model, name, cols, rows)? else {
                return Ok(None);
            };
            if row != 0 || m.kind != kind {
                return Ok(None);
            }
            weights[i] = m.weights;
        }
        worker.ready.record()?;
        let pending = Pending {
            stream: worker.stream.0,
            done: worker.done.0,
        };
        check("start shared expert", unsafe {
            ds_gpu_shared_window(
                pending.stream,
                worker.ready.0,
                pending.done,
                weights[0],
                weights[1],
                weights[2],
                input,
                worker.hidden.address,
                b.contributions,
                b.uses,
                b.width as u32,
                b.dim as u32,
                n as u32,
                kind as u32,
            )
        })?;
        Ok(Some(pending))
    }
}

#[cfg(test)]
#[test]
#[ignore = "requires HIP"]
fn side_window_preserves_slots_and_results() -> io::Result<()> {
    use super::super::{ds_gpu_download, ds_gpu_upload};
    use super::ds_gpu_zero;
    use super::{
        PrefillUse, ds_gpu_prefill_expert_q8, ds_gpu_prefill_gate_up, ds_gpu_prefill_matvec,
        ds_gpu_quantize_expert_q8_1,
    };
    const D: usize = 512;
    const W: usize = 256;
    let worker = Worker::new(W)?;
    let rows = Buffer::new(4 * D * 4)?;
    let q = Buffer::new(4 * D / 32 * 36)?;
    let target = Buffer::new(8 * D * 4)?;
    let plan = Buffer::new(4 * size_of::<PrefillUse>())?;
    let x: Vec<_> = (0..4 * D)
        .map(|i| ((i * 13 % 193) as f32 - 96.) / 97.)
        .collect();
    let read = || -> io::Result<Vec<u32>> {
        let mut bits = vec![0u32; 8 * D];
        check("read contributions", unsafe {
            ds_gpu_download(bits.as_mut_ptr().cast(), target.address, target.bytes)
        })?;
        Ok(bits)
    };
    for (kind, block, bytes) in [(8, 32, 34), (13, 256, 176)] {
        let stride = D * W / block * bytes;
        let mut data = vec![0u8; 3 * stride];
        for (i, b) in data.chunks_exact_mut(bytes).enumerate() {
            for (j, v) in b.iter_mut().enumerate() {
                *v = (i * 17 + j * 41) as u8;
            }
            b[..4].copy_from_slice(&[1, 14, 17, 16]);
        }
        let weights = Buffer::new(data.len())?;
        let (gate, up, down) = (weights.address, weights.at(stride), weights.at(2 * stride));
        unsafe {
            check(
                "weights",
                ds_gpu_upload(weights.address, data.as_ptr().cast(), data.len()),
            )?;
            check(
                "input",
                ds_gpu_upload(rows.address, x.as_ptr().cast(), rows.bytes),
            )?;
            check(
                "pack",
                ds_gpu_quantize_expert_q8_1(rows.address, q.address, D as u32, 4),
            )?;
        }
        for n in 2..=4 {
            let uses: Vec<_> = (0..n)
                .map(|i| PrefillUse {
                    token: n - i - 1,
                    slot: 2 * i,
                    scale: 0.25,
                })
                .collect();
            let (dim, width) = (D as u32, W as u32);
            let tmp = worker.hidden.address;
            let input = if kind == 8 { q.address } else { rows.address };
            unsafe {
                check(
                    "plan",
                    ds_gpu_upload(
                        plan.address,
                        uses.as_ptr().cast(),
                        size_of_val(uses.as_slice()),
                    ),
                )?;
                check("clear", ds_gpu_zero(target.address, target.bytes))?;
                if kind == 8 {
                    let packed = worker.hidden.at(4 * W * 4);
                    check(
                        "gate",
                        ds_gpu_prefill_expert_q8(
                            8,
                            gate,
                            up,
                            input,
                            tmp,
                            plan.address,
                            width,
                            dim,
                            n,
                            false,
                            std::ptr::null_mut(),
                            0,
                            true,
                            false,
                            false,
                        ),
                    )?;
                    check("hidden", ds_gpu_quantize_expert_q8_1(tmp, packed, width, n))?;
                    check(
                        "down",
                        ds_gpu_prefill_expert_q8(
                            8,
                            down,
                            std::ptr::null(),
                            packed,
                            target.address,
                            plan.address,
                            dim,
                            width,
                            n,
                            true,
                            std::ptr::null_mut(),
                            0,
                            true,
                            false,
                            false,
                        ),
                    )?;
                } else {
                    check(
                        "gate",
                        ds_gpu_prefill_gate_up(
                            13,
                            gate,
                            up,
                            input,
                            tmp,
                            plan.address,
                            width,
                            dim,
                            n,
                            false,
                        ),
                    )?;
                    check(
                        "down",
                        ds_gpu_prefill_matvec(
                            13,
                            down,
                            tmp,
                            target.address,
                            plan.address,
                            dim,
                            width,
                            n,
                            true,
                            true,
                            false,
                        ),
                    )?;
                }
            }
            let expected = read()?;
            assert!(expected.iter().any(|&b| b != 0));
            check("clear", unsafe {
                ds_gpu_zero(target.address, target.bytes)
            })?;
            check("clear hidden", unsafe {
                ds_gpu_zero(tmp, worker.hidden.bytes)
            })?;
            worker.ready.record()?;
            let fence = Pending {
                stream: worker.stream.0,
                done: worker.done.0,
            };
            check("side", unsafe {
                ds_gpu_shared_window(
                    fence.stream,
                    worker.ready.0,
                    fence.done,
                    gate,
                    up,
                    down,
                    input,
                    tmp,
                    target.address,
                    plan.address,
                    width,
                    dim,
                    n,
                    kind,
                )
            })?;
            fence.join()?;
            assert!(read()? == expected, "kind={kind} n={n}");
        }
    }
    Ok(())
}
