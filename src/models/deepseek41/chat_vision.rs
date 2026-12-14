//! Optional local SVE1 image encoder, loaded only for multimodal requests.
use super::{IMAGE, Prompt};
use base64::{Engine, engine::general_purpose::STANDARD};
use std::{env, io, path::PathBuf, process::Stdio, time::Duration};
use tempfile::TempDir;
use tokio::{
    io::{AsyncBufReadExt, AsyncWriteExt, BufReader},
    process::{Child, ChildStdout, Command},
};
pub struct Vision {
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
        Ok(Self { child, reader })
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
impl Prompt {
    pub async fn encode_images(
        &mut self,
        vision: &mut Option<Vision>,
    ) -> io::Result<(Option<TempDir>, Vec<PathBuf>)> {
        if self.images.is_empty() {
            return Ok((None, vec![]));
        }
        let dir =
            tempfile::tempdir_in(env::var_os("XDG_RUNTIME_DIR").unwrap_or_else(|| "/tmp".into()))?;
        let mut counts = Vec::new();
        let mut files = vec![];
        for (i, url) in self.images.iter().enumerate() {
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
            let input = dir.path().join(format!("{i}.img"));
            let out = input.with_extension("sve");
            std::fs::write(&input, blob)?;
            let count = tokio::time::timeout(Duration::from_secs(180), async {
                if vision.is_none() {
                    *vision = Some(Vision::start().await?);
                }
                vision.as_mut().unwrap().encode(&input, &out).await
            })
            .await??;
            files.push(out);
            counts.push(count);
        }
        self.expand_images(&counts)?;
        Ok((Some(dir), files))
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
