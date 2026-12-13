//! Offline comparison against the published 2K teacher cuts.
//! The benchmark consumes original token IDs verbatim, including any BOS.
use super::super::VOCAB;
use super::{DeepSeek41, GenerationInput, GenerationSettings, Trace, dspark, generate};
use serde_json::{Value, json};
use std::{
    fs::File,
    io::{self, Read, Seek, SeekFrom, Write},
    path::Path,
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;
pub(super) const ROWS: usize = 2048;
pub(super) const PREFIX: usize = 1920;
const CUTS: [usize; 4] = [0, 76, 248, 296];
const ROW_BYTES: usize = VOCAB * 4;

struct Cut {
    file: File,
    ids: Vec<u32>,
}

impl Cut {
    fn open(dir: &Path, id: usize) -> Result<Self> {
        let mut file = File::open(dir.join(format!("eval2k-{id:03}.safetensors")))?;
        let mut size = [0; 8];
        file.read_exact(&mut size)?;
        let size = u64::from_le_bytes(size);
        if size > 65536 {
            return Err("invalid teacher header length".into());
        }
        let mut header = vec![0; size as usize];
        file.read_exact(&mut header)?;
        let header: Value = serde_json::from_slice(&header)?;
        let end = ROWS * ROW_BYTES;
        // Accept only the two tensors and layout used by this dataset.
        if header["logits"] != json!({"shape":[ROWS,VOCAB],"dtype":"F32","data_offsets":[0,end]})
            || header["input_ids"]
                != json!({"shape":[ROWS],"dtype":"I32","data_offsets":[end,end+4*ROWS]})
            || file.metadata()?.len() != 8 + size + (end + 4 * ROWS) as u64
        {
            return Err("unexpected teacher tensor layout".into());
        }
        let data = 8 + size;
        file.seek(SeekFrom::Start(data + end as u64))?;
        let mut bytes = [0; ROWS * 4];
        file.read_exact(&mut bytes)?;
        let ids = bytes
            .chunks_exact(4)
            .map(|v| u32::from_le_bytes(v.try_into().unwrap()))
            .collect::<Vec<_>>();
        if ids.iter().any(|&id| id as usize >= VOCAB) {
            return Err("invalid teacher token".into());
        }
        // Logit row t predicts the next token after input_ids[t].
        file.seek(SeekFrom::Start(data + ((PREFIX - 1) * ROW_BYTES) as u64))?;
        Ok(Self { file, ids })
    }
}

// KL(teacher || Hayase), in nats. Subtract maxima before exponentiation.
fn divergence(teacher: &[f32], model: &[f32]) -> Result<(f64, bool)> {
    if teacher.is_empty()
        || teacher.len() != model.len()
        || !teacher.iter().chain(model).all(|v| v.is_finite())
    {
        return Err("invalid logits".into());
    }
    let top = |x: &[f32]| (1..x.len()).fold(0, |i, j| if x[j] > x[i] { j } else { i });
    let (i, j) = (top(teacher), top(model));
    let (mut p, mut q, mut sum) = (0., 0., 0.);
    for (&a, &b) in teacher.iter().zip(model) {
        let x = f64::from(a) - f64::from(teacher[i]);
        let y = f64::from(b) - f64::from(model[j]);
        let prob = x.exp();
        p += prob;
        q += y.exp();
        sum += prob * (x - y);
    }
    Ok((sum / p + (q / p).ln(), i == j))
}

pub(super) fn run(
    dir: &Path,
    engine: &mut DeepSeek41<'_>,
    mut draft: Option<&mut dspark::Drafter<'_>>,
    settings: &GenerationSettings,
    trace: &mut Option<Trace>,
    out: &mut impl Write,
) -> Result<()> {
    let mut cuts = CUTS
        .into_iter()
        .map(|id| Cut::open(dir, id))
        .collect::<Result<Vec<_>>>()?;
    for (index, cut) in cuts.iter().enumerate() {
        engine.reset_sequence();
        if let Some(d) = draft.as_mut() {
            d.reset();
        }
        if let Some(t) = trace.as_mut() {
            t.request = Some(index + 1);
            t.started = std::time::Instant::now();
        }
        let input = GenerationInput {
            prompt: cut.ids[..PREFIX].to_vec(),
            text: None,
            tokenizer: None,
            stream: false,
            prefix: None,
        };
        generate(
            engine,
            draft.as_deref_mut(),
            input,
            settings,
            trace,
            io::sink(),
        )?;
    }
    // Separate pass: no draft proposals or generated IDs affect the teacher prefixes.
    let mut bytes = vec![0; ROW_BYTES];
    let mut reference = vec![0.; VOCAB];
    for (id, cut) in CUTS.into_iter().zip(&mut cuts) {
        engine.reset_sequence();
        let mut scores = engine.prefill(&cut.ids[..PREFIX])?;
        let mut kl = 0.;
        let mut hits = 0;
        for t in PREFIX - 1..ROWS - 1 {
            if t >= PREFIX {
                scores = engine.forward(cut.ids[t], true)?.ok_or("missing logits")?;
            }
            cut.file.read_exact(&mut bytes)?;
            for (v, b) in reference.iter_mut().zip(bytes.chunks_exact(4)) {
                *v = f32::from_le_bytes(b.try_into().unwrap());
            }
            let (d, hit) = divergence(&reference, &scores)?;
            kl += d;
            hits += usize::from(hit);
        }
        writeln!(
            out,
            "{}",
            json!({"cut":id,"positions":ROWS-PREFIX,"kl_sum":kl,"hits":hits})
        )?;
        out.flush()?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn kl_uses_teacher_as_reference_and_is_shift_invariant() -> Result<()> {
        let (d, hit) = divergence(&[0., 0.], &[0., 3f32.ln()])?;
        assert!(!hit);
        assert!((d - 0.5 * (4f64 / 3.).ln()).abs() < 1e-7);
        assert_eq!(divergence(&[1000., 999.], &[-1000., -1001.])?, (0., true));
        assert!(divergence(&[0.], &[f32::NAN]).is_err());
        Ok(())
    }
}
