//! Optional DFlash-2 for the official Muse-Glimmer NVFP4 assistant.
use super::*;
#[repr(C)]
struct Conv {
    base: Ptr,
    projection: Ptr,
}
#[repr(C)]
struct Block {
    q: Matrix,
    k: Matrix,
    v: Matrix,
    o: Matrix,
    up: Matrix,
    mul: Matrix,
    down: Matrix,
    input: Ptr,
    post: Ptr,
    qn: Ptr,
    kn: Ptr,
    attention: Conv,
    mlp: Conv,
    kv: Ptr,
}
#[repr(C)]
struct Weights {
    fc: Matrix,
    hidden: Ptr,
    norm: Ptr,
    projection: Ptr,
    pred: Ptr,
    succ: Ptr,
}
pub(super) struct Assistant {
    _loader: Loader,
    weights: Weights,
    blocks: Vec<Block>,
    pub(super) features: Ptr,
    pub(super) width: Option<usize>,
}
// Graph nodes hold pointers to this session's work, edit and draft buffers.
#[derive(Default)]
#[repr(C)]
pub(super) struct Graphs {
    pub(super) exec: [Ptr; 2],
    pub(super) disabled: u32,
}
impl Drop for Graphs {
    fn drop(&mut self) {
        for exec in self.exec {
            if !exec.is_null() {
                unsafe { muse_graph_destroy(exec) };
            }
        }
    }
}
unsafe extern "C" {
    fn muse_graph_destroy(exec: Ptr);
    fn muse_draft(
        w: Ptr,
        embedding: &Matrix,
        head: &Matrix,
        layers: *const Layer,
        norm: Ptr,
        weights: &Weights,
        blocks: *const Block,
        features: Ptr,
        prev: u32,
        pos: u32,
        anchor: u32,
        width: u32,
        tensor: u32,
        graphs: &mut Graphs,
        out: *mut u32,
    ) -> i32;
}
impl Assistant {
    pub(super) fn allocated(&self) -> usize {
        self._loader.allocated
    }

    pub(super) fn load(path: &Path, ctx: usize, width: Option<usize>) -> Result<Self> {
        let ctx = ctx.min(unsafe { muse_local_rows() });
        if !matches!(width, None | Some(2 | 4 | 8 | 12 | MAX_BLOCK)) {
            return Err("invalid Muse draft width".into());
        }
        let cfg: Value = serde_json::from_reader(File::open(path.join("config.json"))?)?;
        let d = &cfg["dflash_config"];
        if cfg["architectures"][0] != "DFlash2DraftModel"
            || cfg["hidden_size"] != D
            || cfg["num_hidden_layers"] != 5
            || cfg["num_key_value_heads"] != 8
            || cfg["num_attention_heads"] != 32
            || cfg["head_dim"] != 128
            || cfg["sliding_window"] != 2048
            || cfg["is_causal"] != false
            || d["mask_token_id"] != 201818
            || d["target_layer_ids"] != serde_json::json!([1, 13, 25, 37, 49])
            || d["conv_group_size"] != 16
            || d["conv_kernel_size"] != 2
            || d["block_size"] != 16
            || cfg["quantization_config"]["quant_algo"] != "W4A16_NVFP4"
        {
            return Err("expected Muse-Glimmer-1.5-30B-NVFP4-assistant".into());
        }
        let mut l = Loader::from_files([path.join("model.safetensors")])?;
        let weights = Weights {
            projection: l.tensor(
                "candidate_selector.hidden_projection.weight",
                "BF16",
                &[256, D],
            )?,
            pred: l.tensor("candidate_selector.predecessor_codebook", "BF16", &[V, 256])?,
            succ: l.tensor("candidate_selector.successor_codebook", "BF16", &[V, 256])?,
            fc: l.matrix("fc", D, 5 * D)?,
            hidden: l.tensor("hidden_norm.weight", "BF16", &[D])?,
            norm: l.tensor("norm.weight", "BF16", &[D])?,
        };
        let mut blocks = Vec::with_capacity(5);
        for i in 0..5 {
            let p = format!("layers.{i}");
            let conv = |l: &mut Loader, name: &str| -> Result<Conv> {
                Ok(Conv {
                    base: l.tensor(&format!("{p}.{name}_conv.base_kernel"), "BF16", &[2, 2, D])?,
                    projection: l.tensor(
                        &format!("{p}.{name}_conv.kernel_projection.weight"),
                        "BF16",
                        &[D / 4, D],
                    )?,
                })
            };
            blocks.push(Block {
                q: l.matrix(&format!("{p}.self_attn.q_proj"), A, D)?,
                k: l.matrix(&format!("{p}.self_attn.k_proj"), 1024, D)?,
                v: l.matrix(&format!("{p}.self_attn.v_proj"), 1024, D)?,
                o: l.matrix(&format!("{p}.self_attn.o_proj"), D, A)?,
                up: l.matrix(&format!("{p}.mlp.up_proj"), F, D)?,
                mul: l.matrix(&format!("{p}.mlp.gate_proj"), F, D)?,
                down: l.matrix(&format!("{p}.mlp.down_proj"), D, F)?,
                input: l.tensor(&format!("{p}.input_layernorm.weight"), "BF16", &[D])?,
                post: l.tensor(
                    &format!("{p}.post_attention_layernorm.weight"),
                    "BF16",
                    &[D],
                )?,
                qn: l.tensor(&format!("{p}.self_attn.q_norm.weight"), "BF16", &[128])?,
                kn: l.tensor(&format!("{p}.self_attn.k_norm.weight"), "BF16", &[128])?,
                attention: conv(&mut l, "attention")?,
                mlp: conv(&mut l, "mlp")?,
                kv: l.alloc((ctx + 64) * 2048 * 4)?,
            });
        }
        let features = l.alloc(ctx * 5 * D * 4)?;
        Ok(Self {
            width,
            _loader: l,
            weights,
            blocks,
            features,
        })
    }
}
impl Session {
    pub(super) fn speculate(
        &mut self,
        anchor: u32,
        prev: usize,
        width: usize,
        out: &mut [u32; MAX_BLOCK],
    ) -> Result<usize> {
        let d = self.draft.as_ref().ok_or("missing Muse assistant")?;
        if prev > self.pos
            || !matches!(width, 2 | 4 | 8 | 12 | MAX_BLOCK)
            || self.ctx - self.pos < width
            || anchor as usize >= V
        {
            return Err("invalid Muse verification block".into());
        }
        ok(unsafe {
            muse_draft(
                self.work,
                &self.embedding,
                &self.head,
                self.layers.as_ptr(),
                self.norm,
                &d.weights,
                d.blocks.as_ptr(),
                d.features,
                prev as u32,
                self.pos as u32,
                anchor,
                width as u32,
                u32::from(self.tensor_prefill),
                &mut self.graphs,
                out.as_mut_ptr(),
            )
        })?;
        let n = out[..width]
            .iter()
            .take_while(|&&id| id != u32::MAX)
            .count();
        if n == 0 || out[..n].iter().any(|&id| id as usize >= V) {
            return Err("non-finite Muse verification score".into());
        }
        self.pos += n;
        Ok(n)
    }
}
