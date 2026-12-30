//! One reusable CUDA graph per Q8 prefill workspace.
use super::{Claim, Gguf, PackedMatvec, WorkBuffers, c_void, check, io, supports_q8_expert};

unsafe extern "C" {
    fn ds_gpu_expert_graph_create(graph: *mut *mut c_void) -> i32;
    fn ds_gpu_expert_graph_destroy(graph: *mut c_void);
    fn ds_gpu_expert_graph_run(
        graph: *mut c_void,
        kind: u32,
        down_kind: u32,
        gate: *const c_void,
        up: *const c_void,
        down: *const c_void,
        input: *const c_void,
        hidden: *mut c_void,
        packed: *mut c_void,
        output: *mut c_void,
        uses: *const c_void,
        rows: u32,
        columns: u32,
        tokens: u32,
        tensor: bool,
    ) -> i32;
}

pub(super) struct Graph(*mut c_void);

impl Graph {
    pub(super) fn new() -> io::Result<Self> {
        let mut graph = std::ptr::null_mut();
        check("create expert graph", unsafe {
            ds_gpu_expert_graph_create(&mut graph)
        })?;
        Ok(Self(graph))
    }
}

impl Drop for Graph {
    fn drop(&mut self) {
        unsafe { ds_gpu_expert_graph_destroy(self.0) }
    }
}

impl PackedMatvec {
    pub(super) fn try_expert_graph(
        &mut self,
        model: &Gguf,
        sources: [(&str, u64); 3],
        claim: Option<Claim>,
        buffers: WorkBuffers,
        count: u32,
    ) -> io::Result<bool> {
        // Preserve individual profiling events. A ready cache slot guarantees
        // all three weights remain available until the launch is queued.
        if count < 3
            || !self.fused_expert_gate_up
            || self.legacy_expert_q8
            || self.profile.is_some()
        {
            return Ok(false);
        }
        let Some(slot) = claim.filter(|slot| slot.hit) else {
            return Ok(false);
        };
        let Some([input, packed]) = buffers.q8 else {
            return Ok(false);
        };
        let Some(graph) = self
            .prefill
            .as_ref()
            .and_then(|s| s.q8.as_ref())
            .and_then(|q| q.graph.as_ref())
            .map(|g| g.0)
        else {
            return Ok(false);
        };
        let [gate, up, down] = sources;
        let kind = model.tensor(gate.0)?.kind;
        let down_kind = model.tensor(down.0)?.kind;
        if !supports_q8_expert(kind)
            || !supports_q8_expert(down_kind)
            || model.tensor(up.0)?.kind != kind
        {
            return Ok(false);
        }
        let shape = (buffers.dim, buffers.width);
        let gate = self.expert_matrix(model, gate, shape, Some((slot, 0)), None)?;
        let up = self.expert_matrix(model, up, shape, Some((slot, 1)), None)?;
        let down = self.expert_matrix(model, down, (shape.1, shape.0), Some((slot, 2)), None)?;
        check("run expert graph", unsafe {
            ds_gpu_expert_graph_run(
                graph,
                kind as u32,
                down_kind as u32,
                gate,
                up,
                down,
                input,
                buffers.gate.cast(),
                packed,
                buffers.contributions.cast(),
                buffers.uses,
                buffers.width as u32,
                buffers.dim as u32,
                count,
                self.k_tensor_prefill,
            )
        })?;
        Ok(true)
    }
}

#[cfg(test)]
#[test]
#[ignore = "requires GB10"]
fn changing_expert_nodes_match_individual_launches() -> io::Result<()> {
    use super::{
        Buffer, PrefillUse, ds_gpu_prefill_expert_q8, ds_gpu_quantize_expert_q8_1, ds_gpu_upload,
    };
    use crate::packed_gpu::ds_gpu_download;
    const N: usize = 25;
    const DIM: usize = 512;
    const WIDTH: usize = 256;
    let graph = Graph::new()?;
    let x = Buffer::new(N * DIM / 32 * 36)?;
    let h = Buffer::new(N * WIDTH * 4)?;
    let z = Buffer::new(N * WIDTH / 32 * 36)?;
    let out = Buffer::new(N * DIM * 4)?;
    let uses = Buffer::new(N * size_of::<PrefillUse>())?;
    let mut input = vec![0u8; x.bytes];
    for (i, block) in input.chunks_exact_mut(36).enumerate() {
        block[..4].copy_from_slice(&0.003f32.to_le_bytes());
        for (j, b) in block[4..].iter_mut().enumerate() {
            *b = (i * 37 + j * 17) as u8;
        }
    }
    check("upload activations", unsafe {
        ds_gpu_upload(x.address, input.as_ptr().cast(), input.len())
    })?;
    for (kind, bytes, n, tensor) in [
        (22, 82, 8, false),
        (16, 66, 25, false),
        (8, 34, 3, false),
        (19, 50, 12, false),
        (19, 50, 25, true),
        (16, 66, 17, true),
        (8, 34, 24, true),
        (22, 82, 6, false),
    ] {
        let stride = DIM * WIDTH / if kind == 8 { 32 } else { 256 } * bytes;
        let mut data = vec![0u8; stride * 3];
        for (i, block) in data.chunks_exact_mut(bytes).enumerate() {
            block[..2].copy_from_slice(&0x1800u16.to_le_bytes());
            for (j, b) in block[2..].iter_mut().enumerate() {
                *b = (i * 73 + j * 31 + n) as u8;
            }
        }
        let w = Buffer::new(data.len())?;
        let routes = (0..n)
            .map(|i| PrefillUse {
                token: ((i + 1) % n) as u32,
                slot: (n - 1 - i) as u32,
                scale: 0.75,
            })
            .collect::<Vec<_>>();
        let read = || -> io::Result<Vec<u32>> {
            let mut bits = vec![0u32; n * DIM];
            check("download expert output", unsafe {
                ds_gpu_download(bits.as_mut_ptr().cast(), out.address, n * DIM * 4)
            })?;
            Ok(bits)
        };
        let (rows, cols, count) = (WIDTH as u32, DIM as u32, n as u32);
        unsafe {
            check(
                "upload weights",
                ds_gpu_upload(w.address, data.as_ptr().cast(), data.len()),
            )?;
            check(
                "upload routes",
                ds_gpu_upload(
                    uses.address,
                    routes.as_ptr().cast(),
                    size_of_val(&routes[..]),
                ),
            )?;
            check(
                "gate/up",
                ds_gpu_prefill_expert_q8(
                    kind,
                    w.address,
                    w.at(stride),
                    x.address,
                    h.address,
                    uses.address,
                    rows,
                    cols,
                    count,
                    false,
                    std::ptr::null_mut(),
                    0,
                    tensor,
                    false,
                    false,
                ),
            )?;
            check(
                "pack",
                ds_gpu_quantize_expert_q8_1(h.address, z.address, rows, count),
            )?;
            check(
                "down",
                ds_gpu_prefill_expert_q8(
                    kind,
                    w.at(2 * stride),
                    std::ptr::null(),
                    z.address,
                    out.address,
                    uses.address,
                    cols,
                    rows,
                    count,
                    true,
                    std::ptr::null_mut(),
                    0,
                    tensor,
                    false,
                    false,
                ),
            )?;
            let expected = read()?;
            assert!(expected.iter().any(|&v| f32::from_bits(v) != 0.0));
            for buf in [&out, &h, &z] {
                check(
                    "clear graph output",
                    super::ds_gpu_zero(buf.address, buf.bytes),
                )?;
            }
            check(
                "replay",
                ds_gpu_expert_graph_run(
                    graph.0,
                    kind,
                    kind,
                    w.address,
                    w.at(stride),
                    w.at(2 * stride),
                    x.address,
                    h.address,
                    z.address,
                    out.address,
                    uses.address,
                    rows,
                    cols,
                    count,
                    tensor,
                ),
            )?;
            assert_eq!(read()?, expected);
        }
    }
    Ok(())
}
