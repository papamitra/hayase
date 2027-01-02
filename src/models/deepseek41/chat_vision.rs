//! Optional local SVE1 image encoder, loaded only for multimodal requests.
use super::{IMAGE, Prompt};
use crate::models::image_cache::{self, Cache};
use base64::{Engine, engine::general_purpose::STANDARD};
use std::{env, io, path::PathBuf, process::Stdio, time::Duration};
use std::{fs::File, os::fd::AsRawFd, sync::Arc};

use tokio::{
    io::{AsyncBufReadExt, AsyncWriteExt, BufReader},
    process::{Child, ChildStdout, Command},
};
// The encoder writes a private SVE1 file. Keep it open after unlinking
// the temporary directory. Each request pins its own handles until prefill.
struct Embedding {
    file: Arc<File>,
    rows: usize,
}

fn path_for(file: &File) -> PathBuf {
    // The in-process model worker reopens each file with its own cursor.
    format!("/proc/self/fd/{}", file.as_raw_fd()).into()
}

pub struct Vision {
    cache: Cache<Embedding>,
    child: Child,
    reader: BufReader<ChildStdout>,
}
fn invalid() -> io::Error {
    io::Error::other("invalid image or encoder")
}
impl Vision {
    async fn start() -> io::Result<Self> {
        let mut child = Command::new(env::var_os("HAYASE_VISION_ENCODER").ok_or_else(invalid)?)
            .env_remove("HAYASE_API_KEY")
            .env_remove("NOTIFY_SOCKET")
            .arg("--mmproj")
            .arg(env::var_os("HAYASE_MMPROJ").ok_or_else(invalid)?)
            .arg("--model")
            .arg(env::var_os("HAYASE_VISION_MODEL").ok_or_else(invalid)?)
            .args(["--threads", "8", "--max-tokens", "1024", "--no-warmup"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .spawn()?;
        let mut reader = BufReader::new(child.stdout.take().unwrap());
        let mut line = String::new();
        reader.read_line(&mut line).await?;
        if line.trim() != "READY 5120" {
            return Err(invalid());
        }
        Ok(Self {
            cache: Cache::new(256 << 20),
            child,
            reader,
        })
    }
    async fn encode(
        &mut self,
        input: &std::path::Path,
        out: &std::path::Path,
    ) -> io::Result<usize> {
        let command = format!("ENC {} {}\n", input.display(), out.display());
        self.child
            .stdin
            .as_mut()
            .unwrap()
            .write_all(command.as_bytes())
            .await?;
        let mut line = String::new();
        self.reader.read_line(&mut line).await?;
        let mut fields = line.split_whitespace();
        if fields.next() != Some("OK") {
            return Err(invalid());
        }
        fields
            .next()
            .and_then(|s| s.parse().ok())
            .filter(|n| (1..=1024).contains(n))
            .ok_or_else(invalid)
    }
}
const MAX_IMAGE_ROWS: usize = 32_768;

fn charge_rows(remaining: &mut usize, rows: usize) -> io::Result<()> {
    *remaining = remaining
        .checked_sub(rows)
        .ok_or(io::ErrorKind::FileTooLarge)?;
    Ok(())
}

impl Prompt {
    pub async fn encode_images(
        &mut self,
        vision: &mut Option<Vision>,
    ) -> io::Result<(Option<Vec<Arc<File>>>, Vec<PathBuf>)> {
        if self.images.is_empty() {
            return Ok((None, vec![]));
        }
        let mut remaining = MAX_IMAGE_ROWS;
        let mut held = Vec::new();
        let mut counts = Vec::new();
        let mut files = vec![];
        for url in &self.images {
            let (meta, encoded) = url.split_once(',').ok_or_else(invalid)?;
            if !matches!(
                meta,
                "data:image/jpeg;base64"
                    | "data:image/jpg;base64"
                    | "data:image/png;base64"
                    | "data:image/webp;base64"
            ) {
                return Err(invalid());
            }
            let blob = STANDARD.decode(encoded).map_err(|_| invalid())?;
            if blob.is_empty() || blob.len() > 10 << 20 {
                return Err(invalid());
            }
            let key = image_cache::key(meta, &blob);
            let entry = if let Some(hit) = vision.as_mut().and_then(|v| v.cache.take(&key)) {
                hit
            } else {
                let dir = tempfile::tempdir_in(
                    env::var_os("XDG_RUNTIME_DIR").unwrap_or_else(|| "/tmp".into()),
                )?;
                let input = dir.path().join("image.img");
                let out = dir.path().join("image.sve");
                std::fs::write(&input, blob)?;
                let rows = tokio::time::timeout(Duration::from_secs(180), async {
                    if vision.is_none() {
                        *vision = Some(Vision::start().await?);
                    }
                    vision.as_mut().unwrap().encode(&input, &out).await
                })
                .await??;
                let file = File::open(out)?;
                if file.metadata()?.len() != (20 + rows * 5120 * 4) as u64 {
                    return Err(invalid());
                }
                Embedding {
                    file: Arc::new(file),
                    rows,
                }
            };
            // Repeated images still occupy a separate span of the context.
            files.push(path_for(&entry.file));
            held.push(Arc::clone(&entry.file));
            counts.push(entry.rows);
            let bytes = 20 + entry.rows * 5120 * 4;
            let rows = entry.rows;
            vision.as_mut().unwrap().cache.insert(key, entry, bytes);
            charge_rows(&mut remaining, rows)?;
        }
        self.expand_images(&counts)?;
        Ok((Some(held), files))
    }

    pub(super) fn expand_images(&mut self, counts: &[usize]) -> io::Result<()> {
        let mut parts = self.text.split(IMAGE);
        let mut text = parts.next().unwrap().to_owned();
        for &count in counts {
            text.push_str(&IMAGE.repeat(count));
            text.push_str(parts.next().ok_or_else(invalid)?);
        }
        if let Some(ranges) = self.special_ranges.take() {
            let mut sizes = counts.iter();
            let mut shifted = Vec::with_capacity(ranges.len());
            let mut offset = 0;
            for range in ranges {
                shifted.push(range.start + offset..range.end + offset);
                if &self.text[range.clone()] == IMAGE {
                    for _ in 1..*sizes.next().ok_or_else(invalid)? {
                        offset += IMAGE.len();
                        shifted.push(range.start + offset..range.end + offset);
                    }
                }
            }
            self.special_ranges = Some(shifted);
        }
        self.text = text;
        Ok(())
    }
}

#[test]
fn unlinked_image_survives_eviction() -> io::Result<()> {
    let mut cache = Cache::new(128);
    let temp = tempfile::tempdir()?;
    let path = temp.path().join("image.sve");
    std::fs::write(&path, [1, 2, 3])?;
    let file = Arc::new(File::open(&path)?);
    drop(temp);
    cache.insert([1; 32], Embedding { file, rows: 1 }, 3);
    let hit = cache.take(&[1; 32]).unwrap();
    let held = Arc::clone(&hit.file);
    cache.insert([1; 32], hit, 3);
    cache.trim(0, 0);
    for _ in 0..2 {
        assert_eq!(std::fs::read(path_for(&held))?, [1, 2, 3]);
    }
    Ok(())
}

#[test]
fn image_budget_includes_repetitions() {
    let mut remaining = MAX_IMAGE_ROWS;
    for _ in 0..32 {
        charge_rows(&mut remaining, 1024).unwrap();
    }
    assert_eq!(remaining, 0);
    assert_eq!(
        charge_rows(&mut remaining, 1).unwrap_err().kind(),
        io::ErrorKind::FileTooLarge
    );
}

#[cfg(feature = "deepseek-recipe")]
#[test]
fn recipe_accepts_more_than_sixteen_images() {
    use super::{Template, json};
    let mut parts =
        vec![json!({"type":"image_url","image_url":{"url":"data:image/png;base64,AA=="}}); 17];
    parts.push(json!({"type":"text","text":"colors"}));
    let mut prompt = Template::Recipe
        .render(json!({"messages":[{"role":"user","content":parts}]}))
        .unwrap();
    assert_eq!(prompt.images.len(), 17);
    prompt.expand_images(&[2; 17]).unwrap();
    assert_eq!(prompt.text.matches(IMAGE).count(), 34);
}

#[cfg(feature = "deepseek-recipe")]
#[tokio::test]
#[ignore = "requires HAYASE_VISION_ENCODER, HAYASE_MMPROJ and HAYASE_VISION_MODEL"]
async fn ds_vision_reorder() -> io::Result<()> {
    use super::{Template, json};
    use std::os::unix::fs::MetadataExt;
    // Synthetic red and blue PNGs of identical size.
    let a = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAADgAAAA4CAIAAAAn5KxJAAAASElEQVR4nO3OQQkAMBADsPo3vTm4bykEIiB5yYT+QFRUVFRUVFRUVHRAfyAqKioqKioqKio6oD8QFRUVFRUVFRUVHdAfiIrePiJyNHVX9iCVAAAAAElFTkSuQmCC";
    let b = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAADgAAAA4CAIAAAAn5KxJAAAASElEQVR4nO3OQQkAMBADsPo3vTm4bykEIiBJ3oj+QFRUVFRUVFRUVHRAfyAqKioqKioqKio6oD8QFRUVFRUVFRUVHdAfiIpePrl7NHXnh0PzAAAAAElFTkSuQmCC";
    let mut encoder = None;
    let mut baseline = Vec::new();
    for urls in [[a, b], [b, a], [b, b]] {
        let images = urls.map(|url| json!({"type":"image_url","image_url":{"url":url}}));
        let mut prompt = Template::Recipe.render(json!({"messages":[{"role":"user","content":[images[0],images[1],{"type":"text","text":"colors"}]}]})).unwrap();
        let start = std::time::Instant::now();
        let (held, paths) = prompt.encode_images(&mut encoder).await?;
        let handles = held.unwrap();
        let mut ids = Vec::new();
        for (file, path) in handles.iter().zip(paths) {
            assert_eq!(file.metadata()?.ino(), path.metadata()?.ino());
            ids.push(file.metadata()?.ino());
            let data = std::fs::read(path)?;
            assert!(data.starts_with(b"SVE1"));
        }
        eprintln!(
            "vision pair {:.2} ms",
            start.elapsed().as_secs_f64() * 1000.
        );
        if baseline.is_empty() {
            assert_ne!(ids[0], ids[1]);
            baseline = ids;
        } else {
            assert_eq!(ids, [baseline[1], baseline[usize::from(urls[1] == b)]]);
        }
    }
    Ok(())
}
