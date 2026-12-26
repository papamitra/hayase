use super::{Result, Shard};
use std::{ffi::c_void, io::Write};
type Ptr = *mut c_void;
unsafe extern "C" {
    #[cfg_attr(feature = "nc-hip-server", link_name = "nc_alloc")]
    fn cudaMalloc(p: *mut Ptr, n: usize) -> i32;
    #[cfg_attr(feature = "nc-hip-server", link_name = "nc_free")]
    fn cudaFree(p: Ptr) -> i32;
    #[cfg_attr(feature = "nc-hip-server", link_name = "nc_copy")]
    fn cudaMemcpy(dst: Ptr, src: *const c_void, n: usize, kind: i32) -> i32;
    fn nc_interleave(bank: Ptr) -> i32;
    fn nc_route(w: Ptr, x: Ptr, bias: Ptr, scratch: Ptr, ids: Ptr, weights: Ptr) -> i32;
    fn nc_down(bank: Ptr, ids: Ptr, weights: Ptr, hidden: Ptr, parts: Ptr, out: Ptr) -> i32;
    fn nc_latent_in(w: Ptr, x: Ptr, y: Ptr) -> i32;
    fn nc_latent_out(w: Ptr, scale: Ptr, x: Ptr, y: Ptr) -> i32;
    fn nc_edit(x: Ptr, basis: Ptr, strength: Ptr) -> i32;
    fn nc_w1(bank: Ptr, ids: Ptr, x: Ptr, y: Ptr) -> i32;
}
fn ok(status: i32) -> Result<()> {
    if status != 0 {
        return Err(format!("NC GPU error {status}").into());
    }
    Ok(())
}
#[cfg(feature = "nc-hip-server")]
unsafe extern "C" {
    fn nc_alloc_bank(gpu: *mut Ptr, host: *mut Ptr, n: usize) -> i32;
    fn nc_free_bank(host: Ptr) -> i32;
}
struct Buffer(Ptr, usize, #[cfg(feature = "nc-hip-server")] Ptr);
impl Drop for Buffer {
    fn drop(&mut self) {
        unsafe {
            #[cfg(feature = "nc-hip-server")]
            if !self.2.is_null() {
                nc_free_bank(self.2);
                return;
            }
            cudaFree(self.0);
        }
    }
}
impl Buffer {
    fn new(n: usize) -> Result<Self> {
        let mut p = std::ptr::null_mut();
        ok(unsafe { cudaMalloc(&mut p, n) })?;
        Ok(Self(
            p,
            n,
            #[cfg(feature = "nc-hip-server")]
            std::ptr::null_mut(),
        ))
    }
    #[cfg(feature = "nc-hip-server")]
    fn bank(n: usize) -> Result<Self> {
        let mut gpu = std::ptr::null_mut();
        let mut host = std::ptr::null_mut();
        ok(unsafe { nc_alloc_bank(&mut gpu, &mut host, n) })?;
        Ok(Self(gpu, n, host))
    }
    fn put(&self, offset: usize, bytes: &[u8]) -> Result<()> {
        if offset > self.1 || bytes.len() > self.1 - offset {
            return Err("NC buffer overflow".into());
        }
        ok(unsafe {
            cudaMemcpy(
                self.0.byte_add(offset),
                bytes.as_ptr().cast(),
                bytes.len(),
                1,
            )
        })
    }
    fn upload(bytes: &[u8]) -> Result<Self> {
        let buf = Self::new(bytes.len())?;
        buf.put(0, bytes)?;
        Ok(buf)
    }
    fn floats(x: &[f32]) -> Result<Self> {
        Self::upload(&x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())
    }
    fn words(&self) -> Result<Vec<u32>> {
        let mut a = vec![0u32; self.1.div_ceil(4)];
        ok(unsafe { cudaMemcpy(a.as_mut_ptr().cast(), self.0, self.1, 2) })?;
        Ok(a)
    }
}
const MATRIX: usize = 4096 * 408;
fn load_bank(shard: &Shard, down: bool) -> Result<Buffer> {
    let (key, rows, cols) = if down {
        ("w2", 768, 4096)
    } else {
        ("w1", 4096, 768)
    };
    let bank = Buffer::new(512 * MATRIX)?;
    let mut temp = vec![0; MATRIX];
    for id in 0..512 {
        let key = format!("layers.14.experts.{id}.{key}.weight");
        let (w, s) = temp.split_at_mut(4096 * 384);
        shard.read(&key, "U8", &[rows, cols / 2], w)?;
        shard.read(&format!("{key}_scale"), "U8", &[rows, cols / 32], s)?;
        bank.put(id * MATRIX, &temp)?;
    }
    ok(unsafe { nc_interleave(bank.0) })?;
    Ok(bank)
}

fn reference(gate: &[u8], bias: &[u8], x: &[f32]) -> Vec<(usize, f64)> {
    let mut rows: Vec<_> = gate
        .chunks_exact(6144)
        .enumerate()
        .map(|(i, row)| {
            let dot: f64 = row
                .chunks_exact(2)
                .zip(x)
                .map(|(b, &v)| {
                    let w = f32::from_le_bytes([0, 0, b[0], b[1]]);
                    f64::from(w) * f64::from(v)
                })
                .sum();
            let s = 1.0 / (1.0 + (-dot).exp());
            let b = f32::from_le_bytes(bias[4 * i..4 * i + 4].try_into().unwrap());
            (i, s, s + f64::from(b))
        })
        .collect();
    rows.sort_by(|a, b| b.2.total_cmp(&a.2));
    let total: f64 = rows[..10].iter().map(|r| r.1).sum();
    rows[..10]
        .iter()
        .map(|r| (r.0, r.1 * 3.16 / total))
        .collect()
}
fn projection(shard: &Shard, id: usize, key: &str, x: &[f64]) -> Result<Vec<f64>> {
    let cols = x.len();
    let rows = 4096 * 768 / cols;
    let mut dst = Vec::with_capacity(rows);
    let name = format!("layers.14.experts.{id}.{key}.weight");
    let mut w = vec![0; 4096 * 384];
    let mut scales = vec![0; 4096 * 24];
    shard.read(&name, "U8", &[rows, cols / 2], &mut w)?;
    shard.read(
        &format!("{name}_scale"),
        "U8",
        &[rows, cols / 32],
        &mut scales,
    )?;
    for r in 0..rows {
        let mut sum = 0f64;
        for (i, &v) in x.iter().enumerate() {
            let q = (w[r * (cols / 2) + i / 2] >> (4 * (i % 2))) & 15;
            let mag = if q & 6 == 0 {
                f64::from(q & 1) * 0.5
            } else {
                (1. + f64::from(q & 1) * 0.5) * 2f64.powi(i32::from((q >> 1) & 3) - 1)
            };
            let scale = 2f64.powi(i32::from(scales[(cols / 32) * r + i / 32]) - 127);
            sum += v * scale * if q < 8 { mag } else { -mag };
        }
        dst.push(sum);
    }
    Ok(dst)
}
struct Latent {
    down: Vec<u8>,
    up: Vec<u8>,
    norm: Vec<u8>,
}
impl Latent {
    fn load(shard: &Shard) -> Result<Self> {
        let read = |name: &str, shape: &[usize]| -> Result<Vec<u8>> {
            let mut data = vec![0; 2 * shape.iter().product::<usize>()];
            shard.read(
                &format!("layers.14.routed_expert_{name}.weight"),
                "BF16",
                shape,
                &mut data,
            )?;
            Ok(data)
        };
        Ok(Self {
            down: read("down_proj", &[768, 3072])?,
            up: read("up_proj", &[3072, 768])?,
            norm: read("norm", &[768])?,
        })
    }
}
fn bf16(b: &[u8]) -> f64 {
    f64::from(f32::from_le_bytes([0, 0, b[0], b[1]]))
}
fn dense(w: &[u8], x: &[f64]) -> Vec<f64> {
    w.chunks_exact(x.len() * 2)
        .map(|r| r.chunks_exact(2).zip(x).map(|(b, v)| bf16(b) * v).sum())
        .collect()
}
fn check_projection(
    latent: &Latent,
    edit: Option<&super::edit::Edit>,
    shard: &Shard,
    expected: &[(usize, f64)],
    x: &[f32],
    y: &Buffer,
) -> Result<()> {
    let x: Vec<_> = x.iter().copied().map(f64::from).collect();
    let x = dense(&latent.down, &x);
    let mut sums = [0f64; 768];
    for &(id, weight) in expected {
        let mut hidden = projection(shard, id, "w1", &x)?;
        for v in &mut hidden {
            *v = (16. * (v.max(0.) / 16.).tanh()).powi(2)
        }
        for (dst, v) in sums.iter_mut().zip(projection(shard, id, "w2", &hidden)?) {
            *dst += weight * v;
        }
    }
    let rms = (sums.iter().map(|v| v * v).sum::<f64>() / 768. + 1e-5).sqrt();
    for (v, w) in sums.iter_mut().zip(latent.norm.chunks_exact(2)) {
        *v = *v / rms * bf16(w);
    }
    let mut projected = dense(&latent.up, &sums);
    if let Some(e) = edit {
        e.apply(&mut projected);
    }
    for (sum, bits) in projected.into_iter().zip(y.words()?) {
        let actual = f64::from(f32::from_bits(bits));
        if !sum.is_finite() || !actual.is_finite() || (sum - actual).abs() > 2e-5 * (1. + sum.abs())
        {
            return Err("MXFP4 expert output mismatch".into());
        }
    }
    Ok(())
}
pub(super) fn check(
    shard: &Shard,
    gate: &[u8],
    bias: &[u8],
    project: bool,
    edit: Option<&super::edit::Edit>,
    out: &mut impl Write,
) -> Result<()> {
    let x: Vec<_> = (0..3072)
        .map(|i| ((i * 73 % 257) as f32 - 128.) / 128.)
        .collect();
    let expected = reference(gate, bias, &x);
    let w = Buffer::upload(gate)?;
    let b = Buffer::upload(bias)?;
    let input = Buffer::floats(&x)?;
    let scores = Buffer::new(512 * 4)?;
    let ids = Buffer::new(40)?;
    let weights = Buffer::new(40)?;
    let banks = project
        .then(|| -> Result<_> { Ok((load_bank(shard, false)?, load_bank(shard, true)?)) })
        .transpose()?;
    let latent = Latent::load(shard)?;
    let down_proj = Buffer::upload(&latent.down)?;
    let up_proj = Buffer::upload(&latent.up)?;
    let norm = Buffer::upload(&latent.norm)?;
    let narrow = Buffer::new(768 * 4)?;
    let wide = Buffer::new(3072 * 4)?;
    let parts = Buffer::new(768 * 10 * 4)?;
    let result = Buffer::new(768 * 4)?;
    let y = Buffer::new(4096 * 10 * 4)?;
    let device_edit = edit
        .map(|e| -> Result<_> { Ok((Buffer::floats(&e.basis)?, Buffer::floats(&e.strength)?)) })
        .transpose()?;
    // GPU-only handoff. The host reads results only for this diagnostic.
    ok(unsafe { nc_route(w.0, input.0, b.0, scores.0, ids.0, weights.0) })?;
    if let Some((bank, down)) = banks.as_ref() {
        ok(unsafe { nc_latent_in(down_proj.0, input.0, narrow.0) })?;
        ok(unsafe { nc_w1(bank.0, ids.0, narrow.0, y.0) })?;
        ok(unsafe { nc_down(down.0, ids.0, weights.0, y.0, parts.0, result.0) })?;
        ok(unsafe { nc_latent_out(up_proj.0, norm.0, result.0, wide.0) })?;
    }
    if let Some((basis, strength)) = &device_edit {
        ok(unsafe { nc_edit(wide.0, basis.0, strength.0) })?;
    }
    for ((id, weight), &(i, v)) in ids
        .words()?
        .into_iter()
        .zip(weights.words()?)
        .zip(&expected)
    {
        let a = f32::from_bits(weight);
        if id as usize != i || !a.is_finite() || (f64::from(a) - v).abs() > 1e-5 {
            return Err("NC route mismatch".into());
        }
    }
    writeln!(out, "GPU top-10 IDs and weights match CPU reference")?;
    if project {
        check_projection(&latent, edit, shard, &expected, &x, &wide)?;
        writeln!(
            out,
            "GPU routed experts match CPU reference (3072 elements)"
        )?;
    }
    Ok(())
}

pub(in crate::models) mod decode;

#[cfg(all(test, feature = "nc-hip-server"))]
#[test]
#[ignore = "requires R9700"]
fn nc_mapped_bank_roundtrip() -> Result<()> {
    let src = Buffer::upload(&[0x5a; 4096])?;
    let mapped = Buffer::bank(src.1)?;
    let dst = Buffer::new(src.1)?;
    // hipMemcpyDefault infers the direction for a mapped allocation.
    ok(unsafe { cudaMemcpy(mapped.0, src.0, src.1, 4) })?;
    ok(unsafe { cudaMemcpy(dst.0, mapped.0, src.1, 4) })?;
    assert_eq!(dst.words()?, vec![0x5a5a5a5a; 1024]);
    Ok(())
}
