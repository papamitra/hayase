//! Pixtral preprocessing and projection for the official Nano checkpoint.
//! https://github.com/mistralai/mistral-common/blob/main/src/mistral_common/tokens/tokenizers/image.py
use super::{IMAGE_ROWS, Ptr, Result, Session, Shard, ok};
use crate::models::image_cache::{self, Cache, Key, LIMIT};
use base64::{Engine, engine::general_purpose::STANDARD};
use image::{ImageFormat, ImageReader, Limits};
use std::collections::{HashMap, HashSet};
use std::io::Cursor;

const D: usize = 2048;
const BANK: usize = 2 * (13 * D * D + 2 * D);
const MEAN: [f32; 3] = [0.48145466, 0.4578275, 0.40821073];
const STD: [f32; 3] = [0.26862954, 0.26130258, 0.27577711];
pub(super) struct Image {
    width: usize,
    height: usize,
    patches: Vec<f32>,
    digest: Key,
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
        let digest = image_cache::key(mime, &data);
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
            digest,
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
// Projected rows stay in the original GPU allocation. Reordering a prompt
// changes only its row indices. Never reuse a tag while snapshots may exist.
const ROW_BYTES: usize = 3072 * 4;
struct Slot {
    start: usize,
    len: usize,
    tag: u32,
}
pub(super) struct Projected {
    active: HashMap<Key, Slot>,
    idle: Cache<Slot>,
    end: usize,
    serial: u32,
    starts: Vec<(usize, u32)>,
}

impl Default for Projected {
    fn default() -> Self {
        Self {
            active: HashMap::new(),
            idle: Cache::new(IMAGE_ROWS),
            end: 0,
            serial: 0,
            starts: Vec::new(),
        }
    }
}

impl Projected {
    fn prepare(
        &mut self,
        images: &[Image],
        mut relocate: impl FnMut(usize, usize, usize) -> Result<()>,
        mut encode: impl FnMut(&Image, usize) -> Result<()>,
    ) -> Result<()> {
        let mut needed = HashSet::new();
        let mut rows = 0;
        let mut missing = Vec::new();
        for image in images {
            if !needed.insert(image.digest) {
                continue;
            }
            rows += image.len();
            if !self.active.contains_key(&image.digest) {
                if let Some(slot) = self.idle.take(&image.digest) {
                    self.active.insert(image.digest, slot);
                } else {
                    missing.push(image);
                }
            }
        }
        // Pin the entire incoming batch before evicting anything.
        for (key, slot) in self.active.extract_if(|key, _| !needed.contains(key)) {
            let len = slot.len;
            self.idle.insert(key, slot, len);
        }
        self.idle
            .trim(LIMIT.saturating_sub(needed.len()), IMAGE_ROWS - rows);
        let extra: usize = missing.iter().map(|image| image.len()).sum();
        if self.end + extra > IMAGE_ROWS {
            // Compact left only under pressure. Scratch avoids overlapping
            // device copies. A failed copy must invalidate all row mappings.
            let mut slots: Vec<_> = self
                .active
                .values_mut()
                .chain(self.idle.values_mut())
                .collect();
            slots.sort_unstable_by_key(|s| s.start);
            self.end = 0;
            for slot in slots {
                if slot.start != self.end {
                    if let Err(error) = relocate(slot.start, self.end, slot.len) {
                        self.active.clear();
                        self.idle.trim(0, 0);
                        self.end = 0;
                        return Err(error);
                    }
                    slot.start = self.end;
                }
                self.end += slot.len;
            }
        }
        for image in missing {
            let serial = self
                .serial
                .checked_add(1)
                .filter(|&v| v < 1 << 31)
                .ok_or("image cache tag space exhausted")?;
            encode(image, self.end)?;
            self.active.insert(
                image.digest,
                Slot {
                    start: self.end,
                    len: image.len(),
                    tag: serial | (1 << 31),
                },
            );
            self.serial = serial;
            self.end += image.len();
        }
        Ok(())
    }

    fn map_rows(&mut self, images: &[Image], ids: &[u32], rows: &mut Vec<u32>) -> Result<()> {
        self.starts.clear();
        rows.clear();
        rows.extend_from_slice(ids);
        let mut patches = rows.iter_mut().enumerate().filter(|(_, id)| **id == 10);
        for image in images {
            let slot = &self.active[&image.digest];
            for i in 0..slot.len {
                let (pos, id) = patches.next().ok_or("missing image patch")?;
                if i == 0 {
                    self.starts.push((pos, slot.tag));
                }
                *id = 262144 + (slot.start + i) as u32;
            }
        }
        Ok(())
    }
}

impl Session {
    // Only snapshot keys see these tags. Keep vocabulary IDs in the model,
    // sampler, and tool retry path. Tag the first patch even if a checkpoint
    // falls partway through an image.
    pub(super) fn cache_ids<'a>(&self, ids: &'a [u32]) -> std::borrow::Cow<'a, [u32]> {
        if self.image_rows.is_empty() {
            return std::borrow::Cow::Borrowed(ids);
        }
        let mut keys = ids.to_vec();
        self.tag_images(&mut keys);
        std::borrow::Cow::Owned(keys)
    }

    pub(super) fn tag_images(&self, ids: &mut [u32]) {
        if self.image_rows.is_empty() {
            return;
        }
        for &(pos, tag) in &self.projected.starts {
            if let Some(id) = ids.get_mut(pos) {
                *id = tag;
            }
        }
    }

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
        let base = self.model.images;
        let scratch = &self.scratch;
        let mut bank = Vec::new();
        self.projected.prepare(
            images,
            |from, to, len| {
                let bytes = len * ROW_BYTES;
                if bytes > scratch.1 {
                    return Err("insufficient image copy scratch".into());
                }
                unsafe {
                    ok(super::super::cudaMemcpy(
                        scratch.0,
                        base.byte_add(from * ROW_BYTES),
                        bytes,
                        3,
                    ))?;
                    ok(super::super::cudaMemcpy(
                        base.byte_add(to * ROW_BYTES),
                        scratch.0,
                        bytes,
                        3,
                    ))
                }
            },
            |image, offset| {
                if bank.capacity() == 0 {
                    bank.reserve_exact(BANK);
                }
                project(
                    &self.vision_shards,
                    scratch,
                    unsafe { base.byte_add(offset * ROW_BYTES) },
                    image,
                    &mut bank,
                    &cancelled,
                )
            },
        )?;
        self.projected.map_rows(images, ids, &mut self.image_rows)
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
        assert_eq!(16 * w * h, IMAGE_ROWS);
        assert_eq!(IMAGE_ROWS, 48400);
    }

    #[test]
    fn projections_follow_content_across_reordering() -> Result<()> {
        let solid = |red| -> Result<Image> {
            let mut data = Cursor::new(Vec::new());
            image::RgbImage::from_pixel(28, 56, image::Rgb([red, 0, 0]))
                .write_to(&mut data, ImageFormat::Png)?;
            Image::decode(
                &format!(
                    "data:image/png;base64,{}",
                    STANDARD.encode(data.into_inner())
                ),
                2,
            )
        };
        let mut cache = Projected::default();
        let mut calls = vec![];
        let mut rows = vec![];
        for colors in [vec![1, 2], vec![2, 1, 2], vec![3], vec![1, 3]] {
            let images = colors.into_iter().map(solid).collect::<Result<Vec<_>>>()?;
            cache.prepare(
                &images,
                |_, _, _| unreachable!(),
                |_, at| {
                    calls.push(at);
                    Ok(())
                },
            )?;
            let mut ids = vec![1];
            for image in &images {
                image.tokens(&mut ids);
            }
            cache.map_rows(&images, &ids, &mut rows)?;
            if images.len() == 3 {
                assert_eq!(
                    rows,
                    [
                        1, 262146, 12, 262147, 13, 262144, 12, 262145, 13, 262146, 12, 262147, 13
                    ]
                );
                assert_eq!(cache.starts[0].1, cache.starts[2].1);
                assert_ne!(cache.starts[0].1, cache.starts[1].1);
            }
        }
        assert_eq!(calls, [0, 2, 4]);
        Ok(())
    }

    #[test]
    fn projection_pressure_and_cancellation() -> Result<()> {
        let image = |i| Image {
            width: 55,
            height: 55,
            patches: vec![],
            digest: [i; 32],
        };
        let mut c = Projected::default();
        let n = IMAGE_ROWS / 3025;
        let first = (0..n as u8).map(image).collect::<Vec<_>>();
        c.prepare(&first, |_, _, _| unreachable!(), |_, _| Ok(()))?;
        let mut next: Vec<_> = (1..=n as u8).map(image).collect();
        let mut copies = 0;
        assert!(
            c.prepare(
                &next,
                |from, to, len| {
                    assert_eq!(from, to + len);
                    copies += 1;
                    Ok(())
                },
                |_, _| Err("cancelled".into())
            )
            .is_err()
        );
        assert_eq!(copies, n - 1);
        assert!(!c.active.contains_key(&[n as u8; 32]));
        next.reverse();
        c.prepare(
            &next,
            |_, _, _| unreachable!(),
            |_, at| {
                assert_eq!(at, (n - 1) * 3025);
                Ok(())
            },
        )?;
        assert!(c.end <= IMAGE_ROWS);
        Ok(())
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
            digest: [0; 32],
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
