//! Still images for the official NVFP4 checkpoint. See also cuda/muse_vision.cuh.
use super::{D, Loader, Ptr, Result, Session, V, chat::Message, muse_end, ok};
use base64::{Engine, engine::general_purpose::STANDARD};
use image::{ImageFormat, ImageReader, Limits, imageops::FilterType};
use std::{io::Cursor, ptr::null_mut};
const C: usize = 1536;
const H: usize = 8960;
const PATCH: u32 = 200092;
const MAX: usize = 4096;
// The image projector has its own bounded output arena, independent of text context.
const IMAGE_ROWS: usize = 8192;

#[repr(C)]
struct Norm(Ptr, Ptr);
#[repr(C)]
struct Linear {
    weight: Ptr,
    scale: Ptr,
    global: Ptr,
    bias: Ptr,
}
#[repr(C)]
struct Layer {
    first: Norm,
    second: Norm,
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    up: Linear,
    down: Linear,
}
#[repr(C)]
struct Model {
    pre: Norm,
    post: Norm,
    positions: Ptr,
    patch: Linear,
    fc1: Linear,
    fc2: Linear,
    projection: Linear,
}
pub struct Vision {
    model: Model,
    layers: Vec<Layer>,
    work: Ptr,
    handle: Ptr,
    output: Ptr,
}
unsafe extern "C" {
    fn muse_vision_size() -> usize;
    fn muse_vision_init(handle: *mut Ptr) -> i32;
    fn muse_image(
        work: Ptr,
        handle: Ptr,
        model: &Model,
        layers: *const Layer,
        pixels: *const f32,
        h: i32,
        w: i32,
        out: Ptr,
    ) -> i32;
}
impl Drop for Vision {
    fn drop(&mut self) {
        unsafe { muse_end(self.handle) }
    }
}
fn norm(l: &mut Loader, name: &str) -> Result<Norm> {
    Ok(Norm(
        l.tensor(&format!("{name}.weight"), "BF16", &[C])?,
        l.tensor(&format!("{name}.bias"), "BF16", &[C])?,
    ))
}
enum Format {
    Bf16,
    Mxfp8,
    Nvfp4,
}
fn linear(l: &mut Loader, name: &str, n: usize, k: usize, format: Format) -> Result<Linear> {
    let mut tensor = |suffix: &str, dtype: &str, shape: &[usize]| {
        l.tensor(&format!("{name}.{suffix}"), dtype, shape)
    };
    let mut m = Linear {
        weight: null_mut(),
        scale: null_mut(),
        global: null_mut(),
        bias: null_mut(),
    };
    match format {
        Format::Bf16 => {
            m.weight = tensor("weight", "BF16", &[n, k])?;
            return Ok(m);
        }
        Format::Mxfp8 => {
            m.weight = tensor("weight", "F8_E4M3", &[n, k])?;
            m.scale = tensor("weight_scale_inv", "U8", &[n, k / 32])?;
        }
        Format::Nvfp4 => {
            m.weight = tensor("weight", "U8", &[n, k / 2])?;
            m.scale = tensor("weight_scale", "F8_E4M3", &[n, k / 16])?;
            m.global = tensor("weight_scale_2", "F32", &[1])?;
        }
    }
    m.bias = tensor("bias", "BF16", &[n])?;
    Ok(m)
}
impl Vision {
    pub fn load(l: &mut Loader) -> Result<Option<Self>> {
        if !l.tensors.contains_key("model.vision_tower.ln_pre.weight") {
            return Ok(None);
        }
        let model = Model {
            pre: norm(l, "model.vision_tower.ln_pre")?,
            post: norm(l, "model.vision_tower.ln_post")?,
            positions: l.tensor(
                "model.vision_tower.patch_embedder.position_embedding_table.weight",
                "BF16",
                &[1024, C],
            )?,
            patch: linear(
                l,
                "model.vision_tower.patch_embedder.patch_embedding",
                C,
                1176,
                Format::Bf16,
            )?,
            fc1: linear(l, "model.vision_adapter.fc1", 4096, C * 4, Format::Bf16)?,
            fc2: linear(l, "model.vision_adapter.fc2", 4096, 4096, Format::Bf16)?,
            projection: linear(l, "model.vision_projection", D, 4096, Format::Bf16)?,
        };
        let mut layers = Vec::new();
        for i in 0..50 {
            let key = |s: &str| format!("model.vision_tower.layers.{i}.{s}");
            let first = norm(l, &key("norm1"))?;
            let second = norm(l, &key("norm2"))?;
            let mut att = |s: &str| linear(l, &key(s), C, C, Format::Mxfp8);
            layers.push(Layer {
                first,
                second,
                q: att("attn.q_proj")?,
                k: att("attn.k_proj")?,
                v: att("attn.v_proj")?,
                o: att("attn.proj")?,
                up: linear(l, &key("mlp.fc1"), H, C, Format::Nvfp4)?,
                down: linear(l, &key("mlp.fc2"), C, H, Format::Mxfp8)?,
            });
        }
        let work = l.alloc(unsafe { muse_vision_size() })?;
        let output = l.alloc(IMAGE_ROWS * D * 4)?;
        let mut handle = null_mut();
        ok(unsafe { muse_vision_init(&mut handle) })?;
        Ok(Some(Self {
            model,
            layers,
            work,
            handle,
            output,
        }))
    }

    pub fn project(&self, session: &mut Session, images: &[Image]) -> Result<()> {
        let mut start = 0;
        for img in images {
            if start + img.len() > session.ctx.min(IMAGE_ROWS)
                || img.pixels.len() != img.len() * 4 * 1176
            {
                return Err("invalid image grid".into());
            }
            ok(unsafe {
                muse_image(
                    self.work,
                    self.handle,
                    &self.model,
                    self.layers.as_ptr(),
                    img.pixels.as_ptr(),
                    img.h as i32,
                    img.w as i32,
                    self.output.byte_add(start * D * 4),
                )
            })?;
            start += img.len();
        }
        session.images = self.output;
        session.image_count = start as u32;
        Ok(())
    }
}
pub struct Image {
    pixels: Vec<f32>,
    h: usize,
    w: usize,
}
impl Image {
    fn len(&self) -> usize {
        self.h * self.w / 4
    }
}

// Transformers MuseGlimmerImageProcessor.smart_resize and patchify. A still
// repeats the same RGB patch twice along the temporal dimension.
fn grid(width: u32, height: u32) -> Result<(usize, usize)> {
    let ratio = height as f64 / width as f64;
    let h = (height as f64 / 28.).min((MAX as f64 * ratio).sqrt());
    let w = h / ratio;
    let mut options = Vec::new();
    for y in [h.floor() as usize, h.ceil() as usize] {
        for x in [w.floor() as usize, w.ceil() as usize] {
            if x > 0 && y > 0 && x * y <= MAX {
                options.push((2 * x, 2 * y));
            }
        }
    }
    options
        .into_iter()
        .min_by(|&(x, y), &(a, b)| {
            (y as f64 / x as f64 - ratio)
                .abs()
                .total_cmp(&(b as f64 / a as f64 - ratio).abs())
        })
        .ok_or_else(|| "unsupported image aspect ratio".into())
}
fn decode(url: &str, budget: usize) -> Result<Image> {
    let (mime, payload) = url.split_once(',').ok_or("missing image payload")?;
    let format = match mime {
        "data:image/jpeg;base64" => ImageFormat::Jpeg,
        "data:image/png;base64" => ImageFormat::Png,
        _ => return Err("expected inline PNG or JPEG".into()),
    };
    let bytes = STANDARD.decode(payload)?;
    let mut reader = ImageReader::with_format(Cursor::new(bytes), format);
    let mut limits = Limits::default();
    limits.max_image_width = Some(8192);
    limits.max_image_height = Some(8192);
    limits.max_alloc = Some(128 << 20);
    reader.limits(limits);
    let src = reader.decode()?;
    let (w, h) = grid(src.width(), src.height())?;
    if w * h / 4 > budget {
        return Err("image exceeds context".into());
    }
    let rgb = src
        .resize_exact(w as u32 * 14, h as u32 * 14, FilterType::Lanczos3)
        .to_rgb8();
    let mut pixels = Vec::with_capacity(w * h * 1176);
    for y in 0..h {
        for x in 0..w {
            let start = pixels.len();
            for c in 0..3 {
                for dy in 0..14 {
                    for dx in 0..14 {
                        pixels.push(
                            rgb.get_pixel((14 * x + dx) as u32, (14 * y + dy) as u32)[c] as f32
                                / 127.5
                                - 1.,
                        );
                    }
                }
            }
            pixels.extend_from_within(start..);
        }
    }
    Ok(Image { pixels, h, w })
}
pub fn collect(messages: &mut [Message]) -> Result<Vec<Image>> {
    let mut images = Vec::new();
    let mut remaining = IMAGE_ROWS;
    for msg in messages {
        if msg.content.is_string() || msg.content.is_null() && msg.tool_calls.is_some() {
            continue;
        }
        let parts = msg
            .content
            .as_array_mut()
            .ok_or("invalid message content")?;
        for part in parts {
            match part["type"].as_str() {
                Some("text") if part["text"].is_string() => (),
                Some("image_url") if msg.role == "user" => {
                    let img = decode(
                        part["image_url"]["url"]
                            .as_str()
                            .ok_or("missing image URL")?,
                        remaining,
                    )?;
                    remaining -= img.len();
                    images.push(img);
                    *part = serde_json::json!({"type":"image"});
                }
                _ => return Err("unsupported message part".into()),
            }
        }
    }
    Ok(images)
}
// Synthetic row IDs live outside the vocabulary and only enter the prompt.
pub fn expand(ids: &mut Vec<u32>, images: &[Image]) -> Result<()> {
    let mut it = images.iter();
    let mut out = Vec::new();
    let mut offset = V as u32;
    for &id in ids.iter() {
        if id == PATCH {
            let n = it.next().ok_or("unexpected patch")?.len() as u32;
            out.push(200080);
            out.extend(offset..offset + n);
            out.push(200081);
            offset += n;
        } else {
            out.push(id)
        }
    }
    if it.next().is_some() {
        return Err("missing patch".into());
    }
    *ids = out;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn grids_and_placeholders() -> Result<()> {
        assert_eq!(grid(224, 224)?, (16, 16));
        assert_eq!(grid(2800, 2800)?, (128, 128));
        assert!(decode("https://example.org/a.png", 100).is_err());
        let mut ids = vec![200000, PATCH, 7, PATCH];
        let small = || Image {
            w: 4,
            h: 2,
            pixels: Vec::new(),
        };
        expand(&mut ids, &[small(), small()])?;
        let v = V as u32;
        assert_eq!(
            ids,
            [
                200000,
                200080,
                v,
                v + 1,
                200081,
                7,
                200080,
                v + 2,
                v + 3,
                200081
            ]
        );
        assert!(expand(&mut vec![PATCH], &[]).is_err());
        Ok(())
    }
    #[test]
    #[ignore = "requires MUSE_MODEL and MUSE_VISION_REFERENCE from vision_reference.py"]
    fn projected_features() -> Result<()> {
        let root = std::env::var_os("MUSE_MODEL").ok_or("MUSE_MODEL")?;
        let mut loader = Loader::open(std::path::Path::new(&root))?;
        let v = Vision::load(&mut loader)?.ok_or("missing vision")?;
        let pixels: Vec<f32> = (0..24)
            .flat_map(|p| (0..1176).map(move |i| ((p * 588 + i % 588) % 256) as f32 / 127.5 - 1.))
            .collect();
        let mut out = vec![0f32; 6 * D];
        unsafe {
            ok(muse_image(
                v.work,
                v.handle,
                &v.model,
                v.layers.as_ptr(),
                pixels.as_ptr(),
                4,
                6,
                v.output,
            ))?;
            ok(super::super::cudaMemcpy(
                out.as_mut_ptr().cast(),
                v.output,
                out.len() * 4,
                2,
            ))?;
        }
        let bytes = std::fs::read(
            std::env::var_os("MUSE_VISION_REFERENCE").ok_or("MUSE_VISION_REFERENCE")?,
        )?;
        assert_eq!(bytes.len(), out.len() * 4);
        let mut power = 0.;
        let mut error = 0.;
        for (x, y) in out.iter().zip(bytes.chunks_exact(4)) {
            let y = f64::from(f32::from_le_bytes(y.try_into()?));
            power += y * y;
            error += (f64::from(*x) - y).powi(2);
        }
        let relative = (error / power).sqrt();
        eprintln!("vision projection relative L2={relative}");
        assert!(relative < 0.01);
        Ok(())
    }
}
