//! NemoChonk Nano 95B checkpoint and isolated CUDA checks.
mod tekken;
use serde::Deserialize;
use std::{
    collections::BTreeMap,
    ffi::OsString,
    fs::File,
    io::{Read, Write},
    os::unix::fs::FileExt,
    path::Path,
};
#[cfg(any(feature = "cuda", feature = "nc-hip-server"))]
mod edit;
#[cfg(any(feature = "cuda", feature = "nc-hip-server"))]
pub(super) mod gpu;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

#[derive(Deserialize)]
struct Tensor {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [u64; 2],
}
struct Shard {
    file: File,
    start: u64,
    tensors: BTreeMap<String, Tensor>,
}
impl Shard {
    fn open(path: &Path) -> Result<Self> {
        let mut file = File::open(path)?;
        let mut size = [0; 8];
        file.read_exact(&mut size)?;
        let n = u64::from_le_bytes(size);
        if !(2..=100_000_000).contains(&n) {
            return Err("invalid Safetensors header size".into());
        }
        let mut buf = vec![0; n as usize];
        file.read_exact(&mut buf)?;
        let mut entries: BTreeMap<String, serde_json::Value> = serde_json::from_slice(&buf)?;
        entries.remove("__metadata__");
        let tensors = entries
            .into_iter()
            .map(|(k, v)| Ok((k, serde_json::from_value(v)?)))
            .collect::<Result<_>>()?;
        Ok(Self {
            file,
            start: 8 + n,
            tensors,
        })
    }
    fn read(&self, name: &str, dtype: &str, shape: &[usize], dest: &mut [u8]) -> Result<()> {
        let t = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("missing {name}"))?;
        let [a, b] = t.data_offsets;
        if t.dtype != dtype
            || t.shape != shape
            || b.checked_sub(a) != Some(dest.len() as u64)
            || self
                .start
                .checked_add(b)
                .is_none_or(|end| end > self.file.metadata().map_or(0, |m| m.len()))
        {
            return Err(format!("incompatible or incomplete tensor {name}").into());
        }
        self.file.read_exact_at(dest, self.start + a)?;
        Ok(())
    }
}
pub(super) fn probe(args: &mut impl Iterator<Item = OsString>, out: &mut impl Write) -> Result<()> {
    let dir = args.next().ok_or("--nc-probe MODEL_DIR [--experts]")?;
    let dir = Path::new(&dir);
    let mut experts = false;
    let mut edit_path = None;
    while let Some(arg) = args.next() {
        match arg.to_str() {
            Some("--tokenizer") if !experts && edit_path.is_none() && args.next().is_none() => {
                return tekken::check(dir, out);
            }
            Some("--experts") if !experts => experts = true,
            Some("--uncensor") if edit_path.is_none() => {
                edit_path = Some(args.next().ok_or("missing NC edit file")?)
            }
            _ => return Err("unexpected NC arguments".into()),
        }
    }
    if edit_path.is_some() && !experts {
        return Err("NC edit requires --experts".into());
    }
    let p: serde_json::Value = serde_json::from_reader(File::open(dir.join("params.json"))?)?;
    let m = &p["moe"];
    if p["dim"] != 3072
        || p["n_layers"] != 72
        || m["num_experts"] != 512
        || m["num_experts_per_tok"] != 10
        || m["expert_latent_dim"] != 768
        || m["expert_hidden_dim"] != 4096
        || m["renorm_strategy"] != "NORMALIZED_SIGMOID"
        || m["router_bias_space"] != "score"
        || m["routed_scale"] != 3.16
    {
        return Err("expected NemoChonk Nano 95B routing configuration".into());
    }
    let shard = Shard::open(&dir.join("consolidated-00001-of-00004.safetensors"))?;
    let mut gate = vec![0; 512 * 3072 * 2];
    let mut bias = vec![0; 512 * 4];
    shard.read("layers.14.gate.weight", "BF16", &[512, 3072], &mut gate)?;
    shard.read("layers.14.router_biases", "F32", &[512], &mut bias)?;
    writeln!(out, "NC layer 14 gate and bias validated")?;
    #[cfg(any(feature = "cuda", feature = "nc-hip-server"))]
    {
        let edits = edit_path
            .as_deref()
            .map(Path::new)
            .map(edit::Edit::load)
            .transpose()?;
        gpu::check(
            &shard,
            &gate,
            &bias,
            experts,
            edits.as_ref().map(|v| &v[0]),
            out,
        )?;
    }
    #[cfg(not(any(feature = "cuda", feature = "nc-hip-server")))]
    if experts {
        return Err("--experts requires cuda or nc-hip-server".into());
    }
    Ok(())
}
