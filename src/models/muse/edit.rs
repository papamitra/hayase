//! Rank-two directional edit for the official Muse-Glimmer 1.5 30B NPZ.
//! https://huggingface.co/mrfakename/Muse-Glimmer-1.5-30B-abliterated
use super::{D, Result, Session, cudaMemcpy, ok};
use std::{fs::File, io::Read, path::Path};
use zip::ZipArchive;

const WRITERS: usize = 52 * 2;
const STRIDE: usize = 2 * D;

// Accept only the stored NPY v1 layouts used by this release. No pickles.
fn array(
    z: &mut ZipArchive<File>,
    name: &str,
    dtype: &str,
    shape: &str,
    fortran: bool,
    bytes: usize,
) -> Result<Vec<u8>> {
    let mut f = z.by_name(name)?;
    let mut header = [0u8; 10];
    f.read_exact(&mut header)?;
    let n = u16::from_le_bytes([header[8], header[9]]) as usize;
    if &header[..8] != b"\x93NUMPY\x01\x00" || f.size() != (10 + n + bytes) as u64 {
        return Err(format!("invalid {name} size or format").into());
    }
    let mut meta = vec![0; n];
    f.read_exact(&mut meta)?;
    let order = if fortran { "True" } else { "False" };
    let expected = format!("{{'descr': '{dtype}', 'fortran_order': {order}, 'shape': {shape}, }}");
    if std::str::from_utf8(&meta)?.trim() != expected {
        return Err(format!("unsupported Muse edit layout in {name}").into());
    }
    let mut data = Vec::with_capacity(bytes);
    f.take(bytes as u64 + 1).read_to_end(&mut data)?;
    if data.len() != bytes {
        return Err("invalid Muse edit data".into());
    }
    Ok(data)
}

fn read(path: &Path) -> Result<Vec<f32>> {
    let mut archive = ZipArchive::new(File::open(path)?)?;
    let comps = array(&mut archive, "comps.npy", "<U4", "(2,)", false, 32)?;
    if !comps
        .iter()
        .copied()
        .eq(b"attnmlp\0".iter().copied().flat_map(|b| [b, 0, 0, 0]))
    {
        return Err("unexpected Muse writer order".into());
    }
    let q = array(&mut archive, "Q.npy", "<f4", "(6656, 2)", true, STRIDE * 4)?;
    let gains = array(
        &mut archive,
        "G.npy",
        "<f8",
        "(52, 2, 6656)",
        false,
        WRITERS * D * 8,
    )?;
    let scales = array(
        &mut archive,
        "scales.npy",
        "<f4",
        "(52, 2)",
        false,
        WRITERS * 4,
    )?;
    let q: Vec<f64> = q
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()) as f64)
        .collect();
    let mut out = Vec::with_capacity(WRITERS * STRIDE);
    for (gain, scale) in gains.chunks_exact(D * 8).zip(scales.chunks_exact(4)) {
        let s = f32::from_le_bytes(scale.try_into()?);
        if !s.is_finite() || s < 0. {
            return Err("invalid Muse edit strength".into());
        }
        // P = orth(G * Q). Absorb sqrt(s) into both vectors so CUDA only
        // needs two dot products and two scaled subtractions per row.
        let mut p = q.clone();
        for col in p.chunks_exact_mut(D) {
            for (x, b) in col.iter_mut().zip(gain.chunks_exact(8)) {
                *x *= f64::from_le_bytes(b.try_into()?);
            }
        }
        let (a, b) = p.split_at_mut(D);
        normalize(a)?;
        let dot: f64 = a.iter().zip(&*b).map(|(x, y)| x * y).sum();
        for (x, y) in a.iter().zip(&mut *b) {
            *y -= dot * x;
        }
        normalize(b)?;
        out.extend(p.into_iter().map(|x| x as f32 * s.sqrt()));
    }
    Ok(out)
}
fn normalize(x: &mut [f64]) -> Result<()> {
    let n = x.iter().map(|x| x * x).sum::<f64>().sqrt();
    if !n.is_finite() || n < 1e-12 {
        return Err("invalid Muse edit basis".into());
    }
    for v in x {
        *v /= n;
    }
    Ok(())
}

impl Session {
    pub(super) fn apply_edit(&mut self, edit: Option<&[f32]>) -> Result<()> {
        let Some(data) = edit else { return Ok(()) };
        if data.len() != self.layers.len() * 2 * STRIDE {
            return Err("wrong Muse layer count".into());
        }
        let bytes = std::mem::size_of_val(data);
        let ptr = self._loader.alloc(bytes)?;
        ok(unsafe { cudaMemcpy(ptr, data.as_ptr().cast(), bytes, 1) })?;
        self.graphs = super::draft::Graphs::default();
        for (i, layer) in self.layers.iter_mut().enumerate() {
            layer.edit = unsafe { ptr.byte_add(i * 2 * STRIDE * 4) };
        }
        Ok(())
    }
}
pub(super) fn load(path: Option<&Path>) -> Result<Option<Vec<f32>>> {
    path.map(read).transpose()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "requires MUSE_EDIT"]
    fn basis() -> Result<()> {
        let path = std::env::var_os("MUSE_EDIT").ok_or("MUSE_EDIT")?;
        let data = read(Path::new(&path))?;
        assert_eq!(data.len(), WRITERS * STRIDE);
        for pair in data.chunks_exact(STRIDE) {
            let (a, b) = pair.split_at(D);
            let dot = |x: &[f32], y: &[f32]| {
                x.iter()
                    .zip(y)
                    .map(|(&i, &j)| i as f64 * j as f64)
                    .sum::<f64>()
            };
            assert!(dot(a, b).abs() < 1e-6);
            assert!((dot(a, a) - dot(b, b)).abs() < 1e-6);
        }
        Ok(())
    }
}
