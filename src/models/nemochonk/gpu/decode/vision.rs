//! Pixtral preprocessing and projection for the official Nano checkpoint.
//! https://github.com/mistralai/mistral-common/blob/main/src/mistral_common/tokens/tokenizers/image.py
use super::{IMAGE_ROWS, Ptr, Result, Session, Shard, ok};
use base64::{Engine, engine::general_purpose::STANDARD};
use image::{ImageFormat, ImageReader, Limits};
use std::io::Cursor;

const D: usize = 2048;
const BANK: usize = 2 * (13 * D * D + 2 * D);
const MEAN: [f32; 3] = [0.48145466, 0.4578275, 0.40821073];
const STD: [f32; 3] = [0.26862954, 0.26130258, 0.27577711];
pub(super) struct Image {
    width: usize,
    height: usize,
    patches: Vec<f32>,
}
fn grid(w: usize, h: usize) -> (usize, usize) {
    let ratio = (w.max(h) as f64 / 1540.).max(1.);
    let size = |x: usize| {
        ((x as f64 / ratio).round_ties_even() as usize)
            .max(1)
            .div_ceil(28)
    };
    (size(w), size(h))
}
// Pixel coverage for area resampling. Handle the fractional boundary pixels
// in float, including for nonintegral upsampling to the next 28-pixel grid.
fn spans(src: usize, dst: usize) -> Vec<Vec<(usize, f32)>> {
    (0..dst)
        .map(|i| {
            let a = i * src;
            let b = a + src;
            (a / dst..b.div_ceil(dst))
                .map(|p| {
                    let len = b.min((p + 1) * dst) - a.max(p * dst);
                    (p, len as f32 / src as f32)
                })
                .collect()
        })
        .collect()
}
impl Image {
    pub(super) fn decode(url: &str, budget: usize) -> Result<Self> {
        let (mime, payload) = url.split_once(',').ok_or("missing image data")?;
        let kind = match mime {
            "data:image/png;base64" => ImageFormat::Png,
            "data:image/jpeg;base64" => ImageFormat::Jpeg,
            "data:image/webp;base64" => ImageFormat::WebP,
            "data:image/gif;base64" => ImageFormat::Gif,
            _ => return Err("unsupported image format".into()),
        };
        let data = STANDARD
            .decode(payload)
            .map_err(|_| "invalid image base64")?;
        let (w, h) = ImageReader::with_format(Cursor::new(&data), kind)
            .into_dimensions()
            .map_err(|_| "invalid image data")?;
        if w == 0 || h == 0 || w > 8192 || h > 8192 || w as u64 * h as u64 > 32 * 1024 * 1024 {
            return Err("invalid image size".into());
        }
        let (width, height) = grid(w as usize, h as usize);
        if width * height > budget {
            return Err("image token budget exceeded".into());
        }
        let mut limits = Limits::default();
        limits.max_image_width = Some(8192);
        limits.max_image_height = Some(8192);
        limits.max_alloc = Some(128 << 20);
        let mut reader = ImageReader::with_format(Cursor::new(data), kind);
        reader.limits(limits);
        let rgba = reader
            .decode()
            .map_err(|_| "invalid image data")?
            .into_rgba8();
        let xs = spans(w as usize, width * 28);
        let ys = spans(h as usize, height * 28);
        let mut patches = vec![0.; width * height * 4 * 588];
        for (y, sy) in ys.iter().enumerate() {
            for (x, sx) in xs.iter().enumerate() {
                let mut rgb = [0f32; 3];
                for &(j, dy) in sy {
                    for &(i, dx) in sx {
                        let p = rgba.get_pixel(i as u32, j as u32);
                        let alpha = p[3] as f32 / 255.;
                        for c in 0..3 {
                            rgb[c] += dx * dy * (255. + (p[c] as f32 - 255.) * alpha);
                        }
                    }
                }
                let offset = ((y / 14) * (width * 2) + x / 14) * 588 + (y % 14) * 14 + x % 14;
                for c in 0..3 {
                    patches[offset + c * 196] = (rgb[c] / 255. - MEAN[c]) / STD[c];
                }
            }
        }
        Ok(Self {
            width,
            height,
            patches,
        })
    }
    pub(super) fn len(&self) -> usize {
        self.width * self.height
    }
    pub(super) fn tokens(&self, ids: &mut Vec<u32>) {
        for y in 0..self.height {
            ids.extend(std::iter::repeat_n(10, self.width));
            ids.push(if y + 1 == self.height { 13 } else { 12 });
        }
    }
}

unsafe extern "C" {
    fn nc_vision_stage(stage: i32, n: i32, width: i32, w: Ptr, x: Ptr, out: Ptr) -> i32;
}
fn load(shards: &[Shard], bank: &mut Vec<u8>, stage: usize) -> Result<()> {
    bank.clear();
    let mut read = |key: &str, shape: &[usize]| -> Result<()> {
        let file = shards
            .iter()
            .find(|s| s.tensors.contains_key(key))
            .ok_or("missing vision weight")?;
        let start = bank.len();
        bank.resize(start + shape.iter().product::<usize>() * 2, 0);
        file.read(key, "BF16", shape, &mut bank[start..])
    };
    match stage {
        0 => {
            read("vision_encoder.patch_conv.weight", &[D, 3, 14, 14])?;
            read("vision_encoder.ln_pre.weight", &[D])?;
        }
        31 => {
            read("pre_mm_projector_norm.weight", &[D])?;
            read("patch_merger.merging_layer.weight", &[D, 4 * D])?;
            read("vision_language_adapter.w_in.weight", &[3072, D])?;
            read("vision_language_adapter.w_out.weight", &[3072, 3072])?;
        }
        _ => {
            let p = format!("vision_encoder.transformer.layers.{}", stage - 1);
            read(&format!("{p}.attention_norm.weight"), &[D])?;
            for k in ["wq", "wk", "wv", "wo"] {
                read(&format!("{p}.attention.{k}.weight"), &[D, D])?;
            }
            read(&format!("{p}.ffn_norm.weight"), &[D])?;
            for (k, shape) in [("w1", [3 * D, D]), ("w3", [3 * D, D]), ("w2", [D, 3 * D])] {
                read(&format!("{p}.feed_forward.{k}.weight"), &shape)?;
            }
        }
    }
    if bank.len() > BANK {
        return Err("invalid vision bank".into());
    }
    Ok(())
}
impl Session {
    pub(super) fn encode_images(
        &mut self,
        images: &[Image],
        ids: &[u32],
        cancelled: impl Fn() -> bool,
    ) -> Result<()> {
        if self.model.images.is_null() {
            return Err("NC checkpoint has no vision tower".into());
        }
        let rows = images.iter().map(Image::len).sum::<usize>();
        if rows > IMAGE_ROWS || ids.iter().filter(|&&id| id == 10).count() != rows {
            return Err("invalid image rows".into());
        }
        let mut bank = Vec::with_capacity(BANK);
        let mut offset = 0;
        for image in images {
            project(
                &self.vision_shards,
                &self.scratch,
                unsafe { self.model.images.byte_add(offset * 3072 * 4) },
                image,
                &mut bank,
                &cancelled,
            )?;
            offset += image.len();
        }
        let mut next = 262144;
        self.image_rows = ids
            .iter()
            .map(|&id| {
                if id == 10 {
                    next += 1;
                    next - 1
                } else {
                    id
                }
            })
            .collect();
        Ok(())
    }
}
fn project(
    shards: &[Shard],
    scratch: &super::Buffer,
    output: Ptr,
    image: &Image,
    bank: &mut Vec<u8>,
    cancelled: impl Fn() -> bool,
) -> Result<()> {
    let n = image.len() * 4;
    let bytes = n * D * 4;
    if BANK + bytes * 8 > scratch.1 {
        return Err("insufficient NC image scratch".into());
    }
    let pixels = unsafe {
        std::slice::from_raw_parts(image.patches.as_ptr().cast::<u8>(), image.patches.len() * 4)
    };
    scratch.put(BANK + bytes, pixels)?;
    for stage in 0..32 {
        if cancelled() {
            return Err("cancelled".into());
        }
        load(shards, bank, stage)?;
        scratch.put(0, bank)?;
        ok(unsafe {
            nc_vision_stage(
                stage as i32,
                n as i32,
                (image.width * 2) as i32,
                scratch.0,
                scratch.0.byte_add(BANK),
                output,
            )
        })?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::{Buffer, Loader};
    use super::*;

    #[cfg(feature = "nc-server")]
    #[test]
    fn full_image_history_fits_gb10() {
        let (w, h) = grid(1540, 1540);
        assert_eq!(w * h, 3025);
        assert_eq!(super::super::MAX_IMAGES * w * h, IMAGE_ROWS);
        assert_eq!(IMAGE_ROWS, 48400);
    }

    #[test]
    fn inline_images() -> Result<()> {
        assert_eq!(grid(3080, 1540), (55, 28));
        assert_eq!(grid(1, 8192), (1, 55));
        for (fmt, mime) in [
            (ImageFormat::Png, "png"),
            (ImageFormat::Jpeg, "jpeg"),
            (ImageFormat::WebP, "webp"),
            (ImageFormat::Gif, "gif"),
        ] {
            let mut data = Cursor::new(Vec::new());
            let im = image::RgbImage::from_pixel(28, 56, image::Rgb([255, 0, 0]));
            im.write_to(&mut data, fmt)?;
            let url = format!(
                "data:image/{mime};base64,{}",
                STANDARD.encode(data.into_inner())
            );
            assert!(Image::decode(&url, 1).is_err());
            let img = Image::decode(&url, 2)?;
            assert!((img.patches[0] - (1. - MEAN[0]) / STD[0]).abs() < 0.02);
            assert!((img.patches[196] + MEAN[1] / STD[1]).abs() < 0.02);
            let mut ids = vec![];
            img.tokens(&mut ids);
            assert_eq!(ids, [10, 12, 10, 13]);
        }
        for url in [
            "https://example.invalid",
            "data:image/jpeg;base64,AA==",
            "data:image/png;base64,?",
        ] {
            assert!(Image::decode(url, 2).is_err());
        }
        Ok(())
    }

    #[test]
    fn transparent_webp_uses_white_background() -> Result<()> {
        let mut data = Cursor::new(Vec::new());
        image::RgbaImage::from_pixel(28, 28, image::Rgba([0, 0, 0, 0]))
            .write_to(&mut data, ImageFormat::WebP)?;
        let url = format!(
            "data:image/webp;base64,{}",
            STANDARD.encode(data.into_inner())
        );
        let img = Image::decode(&url, 1)?;
        for c in 0..3 {
            assert!((img.patches[c * 196] - (1. - MEAN[c]) / STD[c]).abs() < 1e-5);
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires NC_MODEL, a GPU and NumPy"]
    fn compare_projection() -> Result<()> {
        let root = std::path::PathBuf::from(std::env::var_os("NC_MODEL").unwrap());
        let loader = Loader::open(&root)?;
        let image = Image {
            width: 3,
            height: 2,
            patches: (0..24 * 588)
                .map(|i| ((i * 37 % 127) as f32 - 63.) / 64.)
                .collect(),
        };
        let scratch = Buffer::new(BANK + 8 * 24 * D * 4)?;
        let out = Buffer::new(6 * 3072 * 4)?;
        project(
            &loader.shards,
            &scratch,
            out.0,
            &image,
            &mut Vec::with_capacity(BANK),
            || false,
        )?;
        let values = out.words()?;
        let reference = std::process::Command::new("python3")
            .args(["-I", "tools/nemochonk/check_vision.py"])
            .arg(root)
            .output()?;
        assert!(reference.status.success());
        assert_eq!(reference.stdout.len(), values.len() * 4);
        let mut err = 0.;
        let mut norm = 0.;
        for (bits, b) in values.iter().zip(reference.stdout.chunks_exact(4)) {
            let expected = f32::from_le_bytes(b.try_into().unwrap()) as f64;
            err += (f32::from_bits(*bits) as f64 - expected).powi(2);
            norm += expected.powi(2);
        }
        let rel = (err / norm).sqrt();
        eprintln!("projection relative L2 {rel:.8}");
        assert!(rel < 1e-3);
        Ok(())
    }
}
