//! Single-sequence text and image inference for Meta Muse-Glimmer 1.5 30B.
#[cfg(feature = "muse-server")]
mod chat;
mod draft;
mod edit;
mod q8;
#[cfg(feature = "muse-server")]
pub(super) mod server;
#[cfg(feature = "muse-server")]
mod tools;
#[cfg(feature = "muse-server")]
mod vision;
use serde_json::Value;
use std::{
    collections::HashMap,
    ffi::{OsString, c_void},
    fs::File,
    io::{Read, Write},
    os::unix::fs::FileExt,
    path::Path,
    ptr::null_mut,
};
use tokenizers::Tokenizer;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;
type Ptr = *mut c_void;
const D: usize = 6656;
const A: usize = 4096;
const F: usize = 19968;
const V: usize = 202048;
const LIMIT: usize = 256 * 1024;
const MAX_BLOCK: usize = 16;

#[repr(C)]
struct Matrix {
    // A null global scale denotes Q8_0 codes with one half scale per 32 values.
    w: Ptr,
    scale: Ptr,
    global: Ptr,
}
#[repr(C)]
struct Layer {
    q: Matrix,
    k: Matrix,
    v: Matrix,
    gate: Matrix,
    out: Matrix,
    up: Matrix,
    mul: Matrix,
    down: Matrix,
    input: Ptr,
    post: Ptr,
    pre: Ptr,
    end: Ptr,
    kv: Ptr,
    edit: Ptr,
}
unsafe extern "C" {
    fn cudaMalloc(p: *mut Ptr, bytes: usize) -> i32;
    fn cudaFree(p: Ptr) -> i32;
    fn cudaGetLastError() -> i32;
    fn cudaMemcpy(dst: Ptr, src: *const c_void, size: usize, kind: i32) -> i32;
    fn muse_tile(w: Ptr, scale: Ptr, rows: u32, cols: u32) -> i32;
    fn muse_workspace() -> usize;
    fn muse_local_rows() -> usize;
    fn muse_wide_size() -> usize;
    fn muse_expand(layers: *const Layer, buffer: Ptr, handle: *mut Ptr) -> i32;
    fn muse_end(handle: Ptr);
    fn muse_run(
        t: Ptr,
        embed: &Matrix,
        layers: *const Layer,
        norm: Ptr,
        head: &Matrix,
        ids: *const u32,
        pos: u32,
        n: u32,
        next: *mut u32,
        logits: *mut f32,
        features: Ptr,
        tensor: u32,
        handle: Ptr,
        wide: Ptr,
        images: Ptr,
        image_count: u32,
    ) -> i32;
}
fn ok(code: i32) -> Result<()> {
    if code != 0 {
        return Err(format!("Muse CUDA error {code}").into());
    }
    Ok(())
}
struct Device(Ptr);
impl Drop for Device {
    fn drop(&mut self) {
        unsafe {
            cudaFree(self.0);
        }
    }
}
struct Loader {
    q8: Option<q8::Source>,
    shards: Vec<File>,
    tensors: HashMap<String, (usize, u64, Value)>,
    buffers: Vec<Device>,
    allocated: usize,
}
impl Loader {
    fn open(dir: &Path) -> Result<Self> {
        let cfg: Value = serde_json::from_reader(File::open(dir.join("config.json"))?)?;
        let c = &cfg["text_config"];
        if cfg["model_type"] != "muse_glimmer"
            || cfg["quantization_config"]["quant_method"] != "modelopt"
            || c["num_hidden_layers"] != 52
            || c["hidden_size"] != D
            || c["head_dim"] != 128
            || c["num_key_value_heads"] != 2
            || c["num_attention_heads"] != 32
            || c["vocab_size"] != V
            || c["intermediate_size"] != F
            || c["sliding_window"] != 2048
            || c["qk_scale_factor"] != 3.87
            || c["rms_norm_eps"] != 1e-5
            || c["post_norm_eps"] != 1e-8
            || c["final_logit_softcapping"] != 20.
            || c["output_multiplier"] != 0.19611613513818404
            || (0..52).any(|i| {
                c["layer_rope_theta"][i].as_f64() != Some(if i % 4 == 3 { 0. } else { 500000. })
                    || c["layer_types"][i]
                        != if i % 4 == 3 {
                            "full_attention"
                        } else {
                            "sliding_attention"
                        }
            })
        {
            return Err("expected Muse-Glimmer-1.5-30B-NVFP4".into());
        }
        Self::from_files((1..=5).map(|i| dir.join(format!("model-{i:05}-of-00005.safetensors"))))
    }
    fn from_files(files: impl IntoIterator<Item = std::path::PathBuf>) -> Result<Self> {
        let mut shards = vec![];
        let mut tensors = HashMap::new();
        for (i, path) in files.into_iter().enumerate() {
            let mut f = File::open(path)?;
            let mut bytes = [0; 8];
            f.read_exact(&mut bytes)?;
            let n = u64::from_le_bytes(bytes);
            if n > 16 << 20 {
                return Err("invalid Muse shard header".into());
            }
            let mut header = vec![0; n as usize];
            f.read_exact(&mut header)?;
            let map: HashMap<String, Value> = serde_json::from_slice(&header)?;
            for (name, item) in map {
                if name != "__metadata__" && tensors.insert(name, (i, 8 + n, item)).is_some() {
                    return Err("duplicate Muse tensor".into());
                }
            }
            shards.push(f);
        }
        Ok(Self {
            q8: None,
            shards,
            tensors,
            buffers: vec![],
            allocated: 0,
        })
    }
    fn alloc(&mut self, n: usize) -> Result<Ptr> {
        self.try_alloc(n)?
            .ok_or_else(|| format!("Muse: cannot allocate {n} CUDA bytes").into())
    }
    fn try_alloc(&mut self, n: usize) -> Result<Option<Ptr>> {
        const CUDA_ERROR_MEMORY_ALLOCATION: i32 = 2;
        let mut p = null_mut();
        let status = unsafe { cudaMalloc(&mut p, n) };
        if status == CUDA_ERROR_MEMORY_ALLOCATION {
            // Do not carry a recoverable allocation failure into the next kernel.
            let last = unsafe { cudaGetLastError() };
            if last != status {
                ok(last)?;
            }
            return Ok(None);
        }
        ok(status)?;
        self.buffers.push(Device(p));
        self.allocated += n;
        Ok(Some(p))
    }
    fn tensor(&mut self, key: &str, dtype: &str, shape: &[usize]) -> Result<Ptr> {
        if self.q8.is_some() && dtype == "BF16" && shape == [D] {
            let dst = self.alloc(D * 2)?;
            self.q8.as_ref().unwrap().norm(key, dst)?;
            return Ok(dst);
        }
        let (file, base, m) = self
            .tensors
            .remove(key)
            .ok_or_else(|| format!("missing {key}"))?;
        let size = shape.iter().product::<usize>()
            * match dtype {
                "BF16" => 2,
                "F32" => 4,
                _ => 1,
            };
        let offset = m["data_offsets"][0]
            .as_u64()
            .ok_or("missing tensor offset")?;
        if m["dtype"] != dtype
            || (m["shape"] != serde_json::json!(shape)
                && !(shape.is_empty() && m["shape"] == serde_json::json!([1])))
            || m["data_offsets"][1].as_u64()
                != Some(offset.checked_add(size as u64).ok_or("bad tensor size")?)
        {
            return Err(format!("unsupported tensor layout {key}").into());
        }
        let p = self.alloc(size)?;
        let mut scratch = vec![0; size.min(8 << 20)];
        for start in (0..size).step_by(scratch.len()) {
            let len = scratch.len().min(size - start);
            self.shards[file].read_exact_at(
                &mut scratch[..len],
                offset
                    .checked_add(base + start as u64)
                    .ok_or("bad tensor offset")?,
            )?;
            ok(unsafe { cudaMemcpy(p.byte_add(start), scratch.as_ptr().cast(), len, 1) })?;
        }
        Ok(p)
    }
    fn matrix(&mut self, key: &str, rows: usize, cols: usize) -> Result<Matrix> {
        if self.q8.is_some() {
            let dst = self.alloc(rows * cols / 32 * 34)?;
            return self.q8.as_mut().unwrap().matrix(key, rows, cols, dst);
        }
        let m = Matrix {
            w: self.tensor(&format!("{key}.weight"), "U8", &[rows, cols / 2])?,
            scale: self.tensor(
                &format!("{key}.weight_scale"),
                "F8_E4M3",
                &[rows, cols / 16],
            )?,
            global: self.tensor(&format!("{key}.weight_scale_2"), "F32", &[])?,
        };
        ok(unsafe { muse_tile(m.w, m.scale, rows.try_into()?, cols.try_into()?) })?;
        Ok(m)
    }
    fn layer(&mut self, i: usize, ctx: usize) -> Result<Layer> {
        let p = format!("model.language_model.layers.{i}");
        let att = format!("{p}.self_attn");
        Ok(Layer {
            q: self.matrix(&format!("{att}.q_proj"), A, D)?,
            k: self.matrix(&format!("{att}.k_proj"), 256, D)?,
            v: self.matrix(&format!("{att}.v_proj"), 256, D)?,
            gate: self.matrix(&format!("{att}.gate_proj"), A, D)?,
            out: self.matrix(&format!("{att}.o_proj"), D, A)?,
            up: self.matrix(&format!("{p}.mlp.up_proj"), F, D)?,
            mul: self.matrix(&format!("{p}.mlp.gate_proj"), F, D)?,
            down: self.matrix(&format!("{p}.mlp.down_proj"), D, F)?,
            input: self.tensor(&format!("{p}.input_layernorm.weight"), "BF16", &[D])?,
            post: self.tensor(
                &format!("{p}.post_attention_layernorm.weight"),
                "BF16",
                &[D],
            )?,
            pre: self.tensor(
                &format!("{p}.pre_feedforward_layernorm.weight"),
                "BF16",
                &[D],
            )?,
            end: self.tensor(
                &format!("{p}.post_feedforward_layernorm.weight"),
                "BF16",
                &[D],
            )?,
            edit: null_mut(),
            kv: self.alloc(
                512 * 4
                    * if i % 4 == 3 {
                        ctx
                    } else {
                        ctx.min(unsafe { muse_local_rows() })
                    },
            )?,
        })
    }
}
struct Wide {
    handle: Ptr,
    buffer: Ptr,
}
impl Wide {
    fn load(loader: &mut Loader, layers: &[Layer]) -> Result<Option<Self>> {
        // GB10 shares RAM with the host. Leave room for DFlash-2, cuBLAS and the OS.
        let bytes = unsafe { muse_wide_size() };
        if crate::memory::host_available().saturating_sub(4 << 30) < bytes {
            return Ok(None);
        }
        let Some(buffer) = loader.try_alloc(bytes)? else {
            return Ok(None);
        };
        let mut handle = null_mut();
        ok(unsafe { muse_expand(layers.as_ptr(), buffer, &mut handle) })?;
        Ok(Some(Self { handle, buffer }))
    }
}
impl Drop for Wide {
    fn drop(&mut self) {
        unsafe { muse_end(self.handle) }
    }
}
struct Session {
    // Release captured nodes before any buffers they reference.
    graphs: draft::Graphs,
    wide: Option<Wide>,
    images: Ptr,
    image_count: u32,
    _loader: Loader,
    layers: Vec<Layer>,
    norm: Ptr,
    head: Matrix,
    embedding: Matrix,
    work: Ptr,
    draft: Option<draft::Assistant>,
    tensor_prefill: bool,
    pos: usize,
    ctx: usize,
}
impl Session {
    fn load(dir: &Path, ctx: usize) -> Result<Self> {
        if !(1..=LIMIT).contains(&ctx) {
            return Err(format!("Muse supports {LIMIT} total tokens").into());
        }
        let (tensor_prefill, wide) = match std::env::var("HAYASE_MUSE_PREFILL").as_deref() {
            Ok("fp32") => (false, false),
            Ok("tensor") => (true, false),
            Ok("wide") | Err(std::env::VarError::NotPresent) => (true, true),
            _ => return Err("HAYASE_MUSE_PREFILL must be fp32, tensor or wide".into()),
        };
        let mut l = if let Some(path) = q8::path(dir)? {
            let mut l = Loader::from_files([])?;
            l.q8 = Some(q8::Source::open(&path)?);
            l
        } else {
            Loader::open(dir)?
        };
        let embedding = l.matrix("model.language_model.embed_tokens", V, D)?;
        let layers: Vec<Layer> = (0..52).map(|i| l.layer(i, ctx)).collect::<Result<_>>()?;
        let norm = l.tensor("model.language_model.norm.weight", "BF16", &[D])?;
        let head = l.matrix("lm_head", V, D)?;
        l.q8 = None;
        let work = l.alloc(unsafe { muse_workspace() })?;
        let wide = if wide && ctx >= 256 {
            let expanded = Wide::load(&mut l, &layers)?;
            if expanded.is_none() {
                eprintln!("Muse: insufficient memory for wide prefill, using tensor prefill");
            }
            expanded
        } else {
            None
        };
        Ok(Self {
            graphs: draft::Graphs::default(),
            _loader: l,
            images: null_mut(),
            image_count: 0,
            layers,
            norm,
            head,
            embedding,
            work,
            draft: None,
            tensor_prefill,
            wide,
            pos: 0,
            ctx,
        })
    }
    fn run(
        &mut self,
        ids: &[u32],
        next: Option<&mut u32>,
        logits: Option<&mut [f32]>,
    ) -> Result<()> {
        if ids.is_empty()
            || ids.len() > self.ctx - self.pos
            || logits.as_ref().is_some_and(|v| v.len() != V)
        {
            return Err("invalid Muse input".into());
        }
        ok(unsafe {
            muse_run(
                self.work,
                &self.embedding,
                self.layers.as_ptr(),
                self.norm,
                &self.head,
                ids.as_ptr(),
                self.pos as u32,
                ids.len() as u32,
                next.map_or(null_mut(), |x| x),
                logits.map_or(null_mut(), |l| l.as_mut_ptr()),
                self.draft.as_ref().map_or(null_mut(), |d| d.features),
                u32::from(self.tensor_prefill),
                self.wide.as_ref().map_or(null_mut(), |w| w.handle),
                self.wide.as_ref().map_or(null_mut(), |w| w.buffer),
                self.images,
                self.image_count,
            )
        })?;
        self.pos += ids.len();
        Ok(())
    }
    fn next(&mut self, ids: &[u32]) -> Result<u32> {
        let mut id = V as u32;
        self.run(ids, Some(&mut id), None)?;
        if id as usize >= V {
            return Err("non-finite Muse logits".into());
        }
        Ok(id)
    }
    #[cfg(test)]
    fn step(&mut self, id: u32, logits: Option<&mut [f32]>) -> Result<()> {
        self.run(&[id], None, logits)
    }
}
fn encode(t: &Tokenizer, prompt: &str) -> Result<Vec<u32>> {
    let mut ids = vec![200000];
    ids.extend_from_slice(t.encode(prompt, false)?.get_ids());
    Ok(ids)
}
#[cfg(test)]
fn greedy(logits: &[f32]) -> Result<u32> {
    if !logits.iter().all(|v| v.is_finite()) {
        return Err("non-finite Muse logits".into());
    }
    Ok((0..logits.len()).fold(0, |best, i| if logits[i] > logits[best] { i } else { best }) as u32)
}
pub(super) fn run(args: &mut impl Iterator<Item = OsString>, out: &mut impl Write) -> Result<()> {
    let root = args.next().ok_or("--muse requires a model directory")?;
    let dir = Path::new(&root);
    let mut text = None;
    let mut n: usize = 32;
    let mut timing = false;
    let mut assistant = None;
    let mut edit_path = None;
    let mut width = None;
    while let Some(s) = args.next() {
        if s == "--timing" {
            timing = true;
            continue;
        }
        let value = args
            .next()
            .ok_or("missing Muse argument")?
            .into_string()
            .map_err(|_| "invalid UTF-8")?;
        match s.to_str() {
            Some("--draft-width") => width = Some(value.parse()?),
            Some("--uncensor") if edit_path.is_none() => edit_path = Some(value),
            Some("--assistant") => assistant = Some(value),
            Some("--prompt") => text = Some(value),
            Some("--max-tokens") => n = value.parse()?,
            _ => {
                return Err(
                    "expected --prompt, --uncensor, --assistant, --draft-width, --timing or --max-tokens"
                        .into(),
                );
            }
        }
    }
    let t = Tokenizer::from_file(dir.join("tokenizer.json"))?;
    let ids = encode(&t, &text.ok_or("missing --prompt")?)?;
    if n == 0 || n > LIMIT.saturating_sub(ids.len()) {
        return Err(format!("Muse requires positive output within {LIMIT} total tokens").into());
    }
    let edits = edit::load(edit_path.as_deref().map(Path::new))?;
    let mut session = Session::load(dir, ids.len() + n)?;
    session.apply_edit(edits.as_deref())?;
    session.configure_draft(assistant.as_deref().map(Path::new), width)?;
    let result = generate(&mut session, &ids, n, timing)?;
    writeln!(out, "{}", t.decode(&result, true)?)?;
    Ok(())
}

impl Session {
    fn configure_draft(&mut self, path: Option<&Path>, width: Option<usize>) -> Result<()> {
        if let Some(path) = path {
            // Q8_0 spends more time streaming the target than expanding the tree.
            let width = width.or(self.head.global.is_null().then_some(MAX_BLOCK));
            let assistant = draft::Assistant::load(path, self.ctx, width)?;
            self.graphs = draft::Graphs::default();
            self.draft = Some(assistant);
        } else if width.is_some() {
            return Err("--draft-width requires --assistant".into());
        }
        Ok(())
    }
}

fn eos(id: u32) -> bool {
    matches!(id, 200001 | 200008)
}
fn generate(session: &mut Session, ids: &[u32], n: usize, timing: bool) -> Result<Vec<u32>> {
    complete(session, ids, n, timing, &mut Prefix::default())
}

// The server owns a single session. Keep only the last confirmed token IDs;
// local attention can rewind only while its entire history still fits.
#[derive(Default)]
struct Prefix {
    ids: Vec<u32>,
    written: usize,
    draft_start: usize,
    draft_end: usize,
}
impl Prefix {
    fn resume(&self, ids: &[u32], ring: usize) -> usize {
        let matched = self.ids.iter().zip(ids).take_while(|(a, b)| a == b).count();
        // Recompute the last token to recover the logits, even on an exact hit.
        let pos = matched.min(ids.len().saturating_sub(1));
        if self.written.saturating_sub(ring) > (pos + 1).saturating_sub(2048) {
            0
        } else {
            pos
        }
    }
}

fn complete(
    session: &mut Session,
    ids: &[u32],
    n: usize,
    timing: bool,
    prefix: &mut Prefix,
) -> Result<Vec<u32>> {
    generate_with(session, ids, n, timing, prefix, true, Session::next, |_| {
        Ok(())
    })
}

#[allow(clippy::too_many_arguments)]
fn generate_with(
    session: &mut Session,
    ids: &[u32],
    n: usize,
    timing: bool,
    prefix: &mut Prefix,
    greedy: bool,
    mut next: impl FnMut(&mut Session, &[u32]) -> Result<u32>,
    mut emit: impl FnMut(u32) -> Result<()>,
) -> Result<Vec<u32>> {
    let reused = prefix.resume(ids, unsafe { muse_local_rows() });
    let mut written = if reused == 0 { 0 } else { prefix.written };
    // A long prompt materializes only the trailing draft window. A rewind
    // before its start must rebuild that window from target features.
    let draft_start = ids.len().saturating_sub(2048);
    let mut cached = if draft_start >= prefix.draft_start {
        prefix.draft_end.min(reused)
    } else {
        0
    };
    // A failed GPU call must not leave a resumable, partially overwritten prefix.
    prefix.ids.clear();
    session.pos = reused;
    let mut generated = vec![];
    let start = std::time::Instant::now();
    let mut id = next(session, &ids[reused..])?;
    let ttft = start.elapsed();
    let mut steps = 1;
    let mut proposed = 0;
    let mut accepted = 0;

    // A wider tree only pays when multiple levels tend to survive verification.
    let mut adaptive_width = 8;
    if !eos(id) {
        emit(id)?;
        generated.push(id);
    }
    while steps < n && !eos(id) {
        let remaining = n - steps;
        let mut tokens = [0u32; MAX_BLOCK];
        let count = if let Some(draft) = session.draft.as_ref().filter(|_| greedy && remaining >= 2)
        {
            let limit = remaining.min(draft.width.unwrap_or(adaptive_width));
            let width = if (12..MAX_BLOCK).contains(&limit) {
                12
            } else {
                1usize << limit.ilog2()
            };
            let base = session.pos;
            written = written.max(base + width);
            let count = session.speculate(id, cached, width, &mut tokens)?;
            if count >= 4 {
                adaptive_width = MAX_BLOCK;
            } else if count <= 2 {
                adaptive_width = 8;
            }
            cached = base;
            proposed += width - 1;
            accepted += count - 1;
            count
        } else {
            tokens[0] = next(session, &[id])?;
            1
        };
        for &token in &tokens[..count] {
            steps += 1;
            id = token;
            if eos(id) {
                break;
            }
            emit(id)?;
            generated.push(id);
        }
    }
    prefix.ids.extend_from_slice(ids);
    prefix
        .ids
        .extend_from_slice(&generated[..generated.len().min(session.pos - ids.len())]);
    prefix.written = written.max(session.pos);
    prefix.draft_start = draft_start;
    prefix.draft_end = cached;
    if timing {
        let decode = start.elapsed() - ttft;
        eprintln!(
            "{}",
            serde_json::json!({
                "cuda_allocated_bytes":session._loader.allocated+session.draft.as_ref().map_or(0, |d| d.allocated()),
                "reused_tokens":reused,"prompt_tokens": ids.len(), "generated_tokens": generated.len(),
                "first_token_ns": ttft.as_nanos(), "decode_ns": decode.as_nanos(),
                "decode_steps": steps - 1, "accepted":accepted,"proposed":proposed,
            })
        );
    }
    Ok(generated)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "requires GB10"]
    fn muse_tile_preserves_blocks() -> Result<()> {
        // Recover the original block number from each packed weight and
        // independently check the corresponding scale, including NaN bytes.
        let mut l = Loader::from_files([])?;
        for cols in [A, D, F, 5 * D] {
            let n = 16 * (cols / 16);
            let mut weights: Vec<u64> = (0..n as u64).map(|i| i | (!i << 32)).collect();
            let mut scales: Vec<u8> = (0..n).map(|i| i as u8).collect();
            let w = l.alloc(n * 8)?;
            let s = l.alloc(n)?;
            unsafe {
                ok(cudaMemcpy(w, weights.as_ptr().cast(), n * 8, 1))?;
                ok(cudaMemcpy(s, scales.as_ptr().cast(), n, 1))?;
                ok(muse_tile(w, s, 16, cols as u32))?;
                ok(cudaMemcpy(weights.as_mut_ptr().cast(), w, n * 8, 2))?;
                ok(cudaMemcpy(scales.as_mut_ptr().cast(), s, n, 2))?;
            }
            let mut at = 0;
            for group in [0, 8] {
                for tile in (0..cols / 16).step_by(32) {
                    for row in group..group + 8 {
                        for lane in 0..32 {
                            let id = (row * (cols / 16) + tile + lane) as u64;
                            assert_eq!(weights[at], id | (!id << 32));
                            assert_eq!(scales[at], id as u8);
                            at += 1;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires GB10, MUSE_MODEL and MUSE_REFERENCE from reference.py"]
    fn muse_reference() -> Result<()> {
        let root = std::env::var_os("MUSE_MODEL").ok_or("MUSE_MODEL")?;
        let dir = Path::new(&root);
        let tokenizer = Tokenizer::from_file(dir.join("tokenizer.json"))?;
        assert_eq!(
            encode(&tokenizer, "日本語でテスト")?,
            [200000, 21764, 16728, 2164, 107459]
        );
        let ids = encode(&tokenizer, "The capital of Japan is")?;
        assert_eq!(ids, [200000, 954, 7963, 323, 11197, 373]);
        let raw = std::fs::read(std::env::var_os("MUSE_REFERENCE").ok_or("MUSE_REFERENCE")?)?;
        assert_eq!(raw.len(), V * 4);
        let reference: Vec<_> = raw
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        let mut session = Session::load(dir, ids.len())?;
        let mut logits = vec![0.; V];
        for &id in &ids[..ids.len() - 1] {
            session.step(id, None)?;
        }
        session.step(*ids.last().unwrap(), Some(&mut logits))?;
        let max = logits
            .iter()
            .zip(&reference)
            .map(|(a, b)| (a - b).abs())
            .fold(0., f32::max);
        eprintln!("max logit delta {max}");
        assert!(greedy(&logits)? == greedy(&reference)?);
        assert!(max < 0.01);

        // Reuse the allocation; causal attention only sees the rewritten prefix.
        drop(session);
        // Distinct rows catch an incorrect stride between adjacent packed tiles.
        let prompt: Vec<u32> = (0..1281).map(|i| (i * 3751 + 783) * 29 % 199998).collect();
        let mut model = Session::load(dir, prompt.len())?;
        model.tensor_prefill = false;
        let mut serial = vec![0.; V];
        let mut prior = 0;
        for n in [1, 2, 4, 8, 12, 15, 18, 32, 64, 96, 128, 160] {
            model.pos = prior;
            for &id in &prompt[prior..n - 1] {
                model.step(id, None)?;
            }
            model.step(prompt[n - 1], Some(&mut serial))?;
            model.pos = 0;
            model.run(&prompt[..n], None, Some(&mut logits))?;
            assert!(
                serial
                    .iter()
                    .zip(&logits)
                    .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()),
                "mismatch at {n} positions"
            );
            model.pos = 0;
            assert_eq!(model.next(&prompt[..n])?, greedy(&logits)?);
            prior = n;
        }

        // Exercise both tensor tile sizes and an FP32 tail on the same IDs.
        let mut sizes = vec![64, 128, 159];
        if model.wide.is_some() {
            // Exercise an unaligned cuBLAS tile and both types of remainder.
            sizes.extend([257, 1025, 1281]);
        }
        for n in sizes {
            model.pos = 0;
            model.tensor_prefill = false;
            model.run(&prompt[..n], None, Some(&mut serial))?;
            model.pos = 0;
            model.tensor_prefill = true;
            model.run(&prompt[..n], None, Some(&mut logits))?;
            let (mut z, mut w, mut diff) = (0.0, 0.0, 0.0);
            for (&a, &b) in serial.iter().zip(&logits) {
                let (a, b) = (f64::from(a), f64::from(b));
                z += a.exp();
                w += b.exp();
                diff += a.exp() * (a - b);
            }
            let kl = diff / z + (w / z).ln();
            assert!(
                kl.is_finite() && kl < 0.001,
                "prefill KL at {n} positions: {kl}"
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "GB10, MUSE_MODEL and MUSE_ASSISTANT; synthetic greedy verification"]
    fn muse_speculative() -> Result<()> {
        let root = std::env::var_os("MUSE_MODEL").ok_or("MUSE_MODEL")?;
        let draft = std::env::var_os("MUSE_ASSISTANT").ok_or("MUSE_ASSISTANT")?;
        let dir = Path::new(&root);
        let t = Tokenizer::from_file(dir.join("tokenizer.json"))?;
        let mut m = Session::load(dir, 1024)?;
        let mut assistant = draft::Assistant::load(Path::new(&draft), 1024, None)?;
        let prompts = [
            "A small program processes one file at a time. ".repeat(8) + "Write the Python implementation with tests and comments.",
            "駅のホームに置き忘れられた青い傘を題材に、日本語で短い物語を書いてください。".to_string(),
            "Explain how a database transaction works using an example with two concurrent writers.".to_string(),
            "ID,price\n1,23\n2,34\n3,45\n4,56\n5,67\n6,".to_string(),
        ];
        for (case, prompt) in prompts.iter().enumerate() {
            let ids = encode(&t, prompt)?;
            eprintln!("case={case} serial");
            let expected = generate(&mut m, &ids, 96, true)?;
            assert!(!expected.is_empty());
            for width in [2, 4, 8, 12, 16, 0] {
                assistant.width = (width != 0).then_some(width);
                m.draft = Some(assistant);
                eprintln!("case={case} width={width}");
                let result = generate(&mut m, &ids, 96, true)?;
                assert!(result == expected, "greedy mismatch at width {width}");
                assistant = m.draft.take().unwrap();
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "GB10, MUSE_MODEL and MUSE_ASSISTANT"]
    fn muse_window_wrap() -> Result<()> {
        let root = std::env::var_os("MUSE_MODEL").ok_or("MUSE_MODEL")?;
        let draft = std::env::var_os("MUSE_ASSISTANT").ok_or("MUSE_ASSISTANT")?;
        let ids: Vec<_> = [200000, 954, 7963, 323, 11197, 373]
            .into_iter()
            .cycle()
            .take(2046)
            .collect();
        let mut m = Session::load(Path::new(&root), ids.len() + 25)?;
        let expected = generate(&mut m, &ids, 25, true)?;
        assert_eq!(expected.len(), 25);
        m.configure_draft(Some(Path::new(&draft)), Some(8))?;
        let mut prefix = Prefix::default();
        assert!(complete(&mut m, &ids, 25, true, &mut prefix)? == expected);
        let mut continued = ids;
        continued.extend_from_slice(&expected[..20]);
        assert_eq!(
            prefix.resume(&continued, unsafe { muse_local_rows() }),
            continued.len() - 1
        );
        assert!(complete(&mut m, &continued, 5, true, &mut prefix)? == expected[20..]);
        Ok(())
    }

    #[test]
    #[ignore = "GB10, MUSE_MODEL, MUSE_ASSISTANT and HAYASE_MUSE_Q8_0"]
    fn muse_q8_graph_boundary() -> Result<()> {
        let root = std::env::var_os("MUSE_MODEL").ok_or("MUSE_MODEL")?;
        let path = std::env::var_os("MUSE_ASSISTANT").ok_or("MUSE_ASSISTANT")?;
        let dir = Path::new(&root);
        let t = Tokenizer::from_file(dir.join("tokenizer.json"))?;
        let text = encode(
            &t,
            "観測所で時刻と気温を記録する。Write a parser for the following records.\n",
        )?;
        let mut ids = vec![text[0]];
        ids.extend(text[1..].iter().copied().cycle().take(8187));
        let mut m = Session::load(dir, 8320)?;
        assert!(m.head.global.is_null() && m.tensor_prefill);
        m.configure_draft(Some(Path::new(&path)), None)?;
        // Force the same eager verification path used after a capture failure.
        m.graphs.disabled = 1;
        let expected = generate(&mut m, &ids, 64, true)?;
        assert!(expected.len() >= 48 && m.graphs.exec.iter().all(|g| g.is_null()));
        m.graphs.disabled = 0;
        for _ in 0..2 {
            let result = generate(&mut m, &ids, 64, true)?;
            assert!(result == expected, "verification changed across 8K");
            assert!(m.graphs.exec.iter().all(|g| !g.is_null()));
        }
        m.configure_draft(Some(Path::new(&path)), None)?;
        assert!(m.graphs.exec.iter().all(|g| g.is_null()));
        assert!(generate(&mut m, &ids, 64, true)? == expected);
        Ok(())
    }

    #[test]
    #[ignore = "GB10, MUSE_MODEL and MUSE_ASSISTANT"]
    fn muse_draft_ring() -> Result<()> {
        let root = std::env::var_os("MUSE_MODEL").ok_or("MUSE_MODEL")?;
        let path = std::env::var_os("MUSE_ASSISTANT").ok_or("MUSE_ASSISTANT")?;
        let ring = unsafe { muse_local_rows() };
        let ids = [200000, 954, 7963, 323, 11197, 373]
            .into_iter()
            .cycle()
            .take(3 * ring + 1)
            .collect::<Vec<_>>();
        let mut session = Session::load(Path::new(&root), LIMIT)?;
        let expected = generate(&mut session, &ids, 16, true)?;
        assert_eq!(expected.len(), 16);
        session.configure_draft(Some(Path::new(&path)), Some(8))?;
        let mut prefix = Prefix::default();
        assert!(complete(&mut session, &ids, 16, true, &mut prefix)? == expected);
        // Rewind and force a different draft width across the same physical boundary.
        session.draft.as_mut().unwrap().width = Some(2);
        assert!(complete(&mut session, &ids, 16, true, &mut prefix)? == expected);
        Ok(())
    }

    unsafe extern "C" {
        fn muse_copy_verified(work: Ptr, width: u32, row: u32, out: *mut f32) -> i32;
    }
    // A synthetic global history exercises the far end of the arena without
    // making every boundary test run a quadratic 256K prefill. The last
    // local window and all DFlash inputs are computed by the real model.
    #[test]
    #[ignore = "GB10, MUSE_MODEL and MUSE_ASSISTANT"]
    fn muse_context_boundary() -> Result<()> {
        let root = std::env::var_os("MUSE_MODEL").ok_or("MUSE_MODEL")?;
        let path = std::env::var_os("MUSE_ASSISTANT").ok_or("MUSE_ASSISTANT")?;
        let mut m = Session::load(Path::new(&root), LIMIT)?;
        m.configure_draft(Some(Path::new(&path)), Some(16))?;
        let prompt = [200000, 954, 7963, 323, 11197, 373].repeat(512);
        m.next(&prompt)?;
        let end = LIMIT - MAX_BLOCK;
        let tail = end - prompt.len();
        for layer in m.layers.iter().skip(3).step_by(4) {
            let mut rows = prompt.len();
            while rows < tail {
                let n = rows.min(tail - rows);
                let stride = 512 * size_of::<f32>();
                unsafe {
                    ok(cudaMemcpy(
                        layer.kv.byte_add(rows * stride),
                        layer.kv,
                        n * stride,
                        3,
                    ))?;
                }
                rows += n;
            }
        }
        m.pos = tail;
        let anchor = m.next(&prompt)?;
        assert_eq!(m.pos, end);
        let mut ids = [0; MAX_BLOCK];
        let n = m.speculate(anchor, 0, MAX_BLOCK, &mut ids)?;
        assert!((1..=MAX_BLOCK).contains(&n));
        let mut scores = vec![vec![0.0; V]; n];
        for (row, values) in scores.iter_mut().enumerate() {
            ok(unsafe { muse_copy_verified(m.work, 16, row as u32, values.as_mut_ptr()) })?;
        }
        let mut serial = vec![0.0; V];
        m.pos = end;
        let mut tok = anchor;
        for (row, &id) in scores.iter().zip(&ids[..n]) {
            m.step(tok, Some(&mut serial))?;
            assert!(
                row.iter()
                    .zip(&serial)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
            tok = greedy(&serial)?;
            assert_eq!(tok, id);
        }
        while m.pos < LIMIT {
            tok = m.next(&[tok])?;
        }
        assert!(m.next(&[tok]).is_err());
        assert!(m.speculate(tok, end, 2, &mut ids).is_err());
        Ok(())
    }

    #[test]
    #[ignore = "GB10, MUSE_MODEL and MUSE_ASSISTANT"]
    fn muse_verified_logits() -> Result<()> {
        compare_verifier(None)
    }

    #[test]
    #[ignore = "requires GB10, MUSE_EDIT, MUSE_MODEL and MUSE_ASSISTANT"]
    fn muse_edited_logits() -> Result<()> {
        let path = std::env::var_os("MUSE_EDIT").ok_or("MUSE_EDIT")?;
        let data = edit::load(Some(Path::new(&path)))?;
        compare_verifier(data.as_deref())
    }

    fn compare_verifier(edit: Option<&[f32]>) -> Result<()> {
        let root = std::env::var_os("MUSE_MODEL").ok_or("MUSE_MODEL")?;
        let path = std::env::var_os("MUSE_ASSISTANT").ok_or("MUSE_ASSISTANT")?;
        let mut m = Session::load(Path::new(&root), 128)?;
        m.configure_draft(Some(Path::new(&path)), None)?;
        let prompt = [200000, 954, 7963, 323, 11197, 373];
        if edit.is_some() {
            let mut original = vec![0.; V];
            let mut edited = vec![0.; V];
            m.run(&prompt, None, Some(&mut original))?;
            m.pos = 0;
            m.apply_edit(edit)?;
            m.run(&prompt, None, Some(&mut edited))?;
            m.pos = 0;
            assert!(edited.iter().all(|v| v.is_finite()));
            assert!(
                original
                    .iter()
                    .zip(edited)
                    .any(|(a, b)| (*a - b).abs() > 1.0e-4)
            );
        }
        let mut anchor = m.next(&prompt)?;
        let mut reference = Session::load(Path::new(&root), 128)?;
        reference.apply_edit(edit)?;
        assert_eq!(reference.next(&prompt)?, anchor);
        let mut prev = 0;
        let mut verified = vec![vec![0.0f32; V]; MAX_BLOCK];
        let mut serial = vec![0.0f32; V];
        for width in [16, 4, 2, 12, 8, 16] {
            let mut ids = [0; MAX_BLOCK];
            let base = m.pos;
            let count = m.speculate(anchor, prev, width, &mut ids)?;
            for (row, values) in verified[..count].iter_mut().enumerate() {
                ok(unsafe {
                    muse_copy_verified(m.work, width as u32, row as u32, values.as_mut_ptr())
                })?;
            }
            for (values, &id) in verified.iter().zip(&ids[..count]) {
                reference.step(anchor, Some(&mut serial))?;
                assert!(
                    values
                        .iter()
                        .zip(&serial)
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                );
                assert_eq!(greedy(&serial)?, id);
                anchor = id;
            }
            prev = base;
        }
        Ok(())
    }

    #[test]
    fn prefix_rewind() {
        let mut prefix = Prefix {
            ids: vec![1; 4100],
            written: 4107,
            draft_start: 0,
            draft_end: 0,
        };
        assert_eq!(prefix.resume(&[1; 4101], 2055), 4100);
        assert_eq!(prefix.resume(&[1; 4099], 2055), 0);
        prefix.written = 2055;
        assert_eq!(prefix.resume(&[1, 1, 2], 2055), 2);
        assert_eq!(prefix.resume(&[1, 1], 2055), 1);
    }

    #[test]
    #[ignore = "GB10, MUSE_MODEL and MUSE_ASSISTANT"]
    fn muse_prefix() -> Result<()> {
        let root = std::env::var_os("MUSE_MODEL").ok_or("MUSE_MODEL")?;
        let path = std::env::var_os("MUSE_ASSISTANT").ok_or("MUSE_ASSISTANT")?;
        let mut m = Session::load(Path::new(&root), 512)?;
        let mut prefix = Prefix::default();
        let mut prompt = [200000, 954, 7963, 323, 11197, 373].repeat(30);
        m.configure_draft(Some(Path::new(&path)), None)?;
        // This serial comparison needs at most 196 slots. Keep it below
        // the wide threshold so only the session under test expands weights.
        let mut reference = Session::load(Path::new(&root), 224)?;
        for i in 0..4 {
            if i == 2 {
                prompt.truncate(137);
                prompt.push(107459);
            }
            let result = complete(&mut m, &prompt, 16, true, &mut prefix)?;
            // Cold serial reference must not overwrite the session under test.
            assert!(result == generate(&mut reference, &prompt, 16, false)?);
            if i == 2 {
                prompt.extend(result);
            }
        }
        Ok(())
    }
}
