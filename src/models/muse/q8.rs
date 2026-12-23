//! Unsloth Muse-Glimmer GGUF text weights. Vision and DFlash use separate loaders.
use super::*;
use crate::gguf::{Gguf, TensorType, Value as Meta};

const FILENAME: &str = "Muse-Glimmer-1.5-30B-Q8_0.gguf";

pub(super) fn path(dir: &Path) -> Result<Option<std::path::PathBuf>> {
    if let Some(path) = std::env::var_os("HAYASE_MUSE_Q8_0") {
        return Ok((path != "off").then(|| path.into()));
    }
    let path = dir.join(FILENAME);
    Ok(path.try_exists()?.then_some(path))
}

const STAGING: usize = 8 << 20;
unsafe extern "C" {
    fn muse_q8_tile(raw: Ptr, weights: Ptr, scales: Ptr, rows: u32, cols: u32, rope: u32) -> i32;
}

pub(super) struct Source {
    file: Gguf,
    staging: Device,
    scratch: Vec<u8>,
}

fn name(key: &str) -> Result<String> {
    match key {
        "lm_head" => return Ok("output.weight".into()),
        "model.language_model.embed_tokens" => return Ok("token_embd.weight".into()),
        "model.language_model.norm.weight" => return Ok("output_norm.weight".into()),
        _ => {}
    }
    let (i, suffix) = key
        .strip_prefix("model.language_model.layers.")
        .and_then(|s| s.split_once('.'))
        .ok_or("invalid Muse weight")?;
    let field = match suffix {
        "self_attn.q_proj" => "attn_q",
        "self_attn.k_proj" => "attn_k",
        "self_attn.v_proj" => "attn_v",
        "self_attn.o_proj" => "attn_output",
        "self_attn.gate_proj" => "attn_gate",
        "mlp.up_proj" => "ffn_up",
        "mlp.gate_proj" => "ffn_gate",
        "mlp.down_proj" => "ffn_down",
        "input_layernorm.weight" => "attn_norm",
        "post_attention_layernorm.weight" => "post_attention_norm",
        "pre_feedforward_layernorm.weight" => "ffn_norm",
        "post_feedforward_layernorm.weight" => "post_ffw_norm",
        _ => return Err(format!("unknown Muse weight {key}").into()),
    };
    Ok(format!("blk.{i}.{field}.weight"))
}
impl Source {
    pub(super) fn open(path: &Path) -> Result<Self> {
        let file = Gguf::open(path)?;
        let meta = &file.metadata;
        let Some(Meta::Array(pattern)) = meta.get("muse-glimmer.attention.sliding_window_pattern")
        else {
            return Err("missing Muse attention pattern".into());
        };
        if meta.get("general.architecture").and_then(Meta::as_str) != Some("muse-glimmer")
            || ![
                ("block_count", 52),
                ("embedding_length", D),
                ("feed_forward_length", F),
                ("attention.head_count", 32),
                ("attention.head_count_kv", 2),
                ("attention.key_length", 128),
                ("attention.value_length", 128),
                ("attention.sliding_window", 2048),
            ]
            .into_iter()
            .all(|(k, v)| {
                meta.get(&format!("muse-glimmer.{k}"))
                    .and_then(Meta::as_u64)
                    == Some(v as u64)
            })
            || pattern.len() != 52
            || !pattern
                .iter()
                .enumerate()
                .all(|(i, v)| matches!(v, Meta::Bool(b) if *b == (i%4 != 3)))
        {
            return Err("expected Muse-Glimmer 1.5 30B GGUF".into());
        }
        // The fused qk kernel applies these constants instead of reading vectors.
        let mut data = [0u8; 128 * 4];
        for i in 0..52 {
            for (projection, expected) in [("q", 3.87f32), ("k", 1.0)] {
                let key = format!("blk.{i}.attn_{projection}_norm.weight");
                let t = file.tensor(&key)?;
                if t.kind != TensorType::F32 || t.bytes != 512 || t.row_bytes != 512 {
                    return Err(format!("invalid {key}").into());
                }
                file.read_rows(&key, 0, &mut data)?;
                if data
                    .chunks_exact(4)
                    .any(|bytes| bytes != expected.to_le_bytes())
                {
                    return Err(format!("unsupported {key} scale").into());
                }
            }
        }
        let mut p = null_mut();
        ok(unsafe { cudaMalloc(&mut p, STAGING) })?;
        Ok(Self {
            file,
            staging: Device(p),
            scratch: vec![0; STAGING],
        })
    }
    fn check(&self, key: &str, kind: TensorType, cols: usize, rows: usize) -> Result<String> {
        let key = name(key)?;
        let t = self.file.tensor(&key)?;
        let mut shape = t.dimensions.clone();
        shape.resize(4, 1);
        if t.kind != kind || shape != [cols as u64, rows as u64, 1, 1] {
            return Err(format!("expected {kind:?} [{cols},{rows}] for {key}").into());
        }
        Ok(key)
    }
    pub(super) fn norm(&self, key: &str, dst: Ptr) -> Result<()> {
        let key = self.check(key, TensorType::F32, D, 1)?;
        let mut data = vec![0; D * 4];
        self.file.read_rows(&key, 0, &mut data)?;
        let mut bf = Vec::with_capacity(D);
        for chunk in data.chunks_exact(4) {
            let bits = u32::from_le_bytes(chunk.try_into()?);
            if !f32::from_bits(bits).is_finite() {
                return Err(format!("invalid {key}").into());
            }
            bf.push(((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16);
        }
        ok(unsafe { cudaMemcpy(dst, bf.as_ptr().cast(), D * 2, 1) })
    }
    pub(super) fn matrix(
        &mut self,
        key: &str,
        rows: usize,
        cols: usize,
        dst: Ptr,
    ) -> Result<Matrix> {
        let key = self.check(key, TensorType::Q8_0, cols, rows)?;
        let stride = cols / 32 * 34;
        // GGUF interleaves the two RoPE halves in each Q/K head.
        // Upload complete heads so the GPU can undo that permutation locally.
        let rope = key.ends_with(".attn_q.weight") || key.ends_with(".attn_k.weight");
        let group = if rope { 128 } else { 8 };
        let chunk = STAGING / stride / group * group;
        let scale = unsafe { dst.byte_add(rows * cols) };
        for start in (0..rows).step_by(chunk) {
            let n = chunk.min(rows - start);
            let raw = &mut self.scratch[..n * stride];
            self.file.read_rows(&key, start as u64, raw)?;
            unsafe {
                ok(cudaMemcpy(
                    self.staging.0,
                    raw.as_ptr().cast(),
                    raw.len(),
                    1,
                ))?;
                ok(muse_q8_tile(
                    self.staging.0,
                    dst.byte_add(start * cols),
                    scale.byte_add(start * cols / 16),
                    n as u32,
                    cols as u32,
                    u32::from(rope),
                ))?;
            }
        }
        Ok(Matrix {
            w: dst,
            scale,
            global: null_mut(),
        })
    }
}

#[test]
#[ignore = "requires GB10"]
fn muse_q8_layout() -> Result<()> {
    // Recover each signed byte and the exact FP16 scale across two RoPE heads.
    const ROWS: usize = 256;
    const COLS: usize = 1024;
    let mut loader = Loader::from_files([])?;
    let bytes = ROWS * COLS;
    let raw: Vec<u8> = (0..bytes / 32 * 34)
        .map(|i| (i * 37 + i / 97) as u8)
        .collect();
    let input = loader.alloc(raw.len())?;
    let weights = loader.alloc(bytes)?;
    let scales = loader.alloc(bytes / 16)?;
    let mut w = vec![0u8; bytes];
    let mut s = vec![0u8; bytes / 16];
    for rope in [false, true] {
        unsafe {
            ok(cudaMemcpy(input, raw.as_ptr().cast(), raw.len(), 1))?;
            ok(muse_q8_tile(
                input,
                weights,
                scales,
                ROWS as u32,
                COLS as u32,
                rope as u32,
            ))?;
            ok(cudaMemcpy(w.as_mut_ptr().cast(), weights, bytes, 2))?;
            ok(cudaMemcpy(s.as_mut_ptr().cast(), scales, bytes / 16, 2))?;
        }
        let mut i = 0;
        for group in (0..ROWS).step_by(8) {
            for tile in (0..COLS / 32).step_by(16) {
                for row in group..group + 8 {
                    let src = if rope {
                        row / 128 * 128 + row % 64 * 2 + row / 64 % 2
                    } else {
                        row
                    };
                    for j in tile..tile + 16 {
                        let off = (src * COLS / 32 + j) * 34;
                        assert_eq!(s[i * 2..i * 2 + 2], raw[off..off + 2]);
                        assert_eq!(w[i * 32..i * 32 + 32], raw[off + 2..off + 34]);
                        i += 1;
                    }
                }
            }
        }
    }
    Ok(())
}
