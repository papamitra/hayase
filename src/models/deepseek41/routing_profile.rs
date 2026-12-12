use std::{
    fs::{File, OpenOptions},
    io::{self, Read, Write},
    os::unix::fs::OpenOptionsExt,
    path::Path,
};

use serde::{Deserialize, Serialize};

use super::{EXPERTS, LAYERS, expert_tensor_names, invalid};
use crate::gguf::{Gguf, Value};
use crate::packed_gpu::{ExpertLayerPlacement, RoutedCacheProfile};

const VERSION: u32 = 1;
const MAX_FILE_BYTES: usize = 1024 * 1024;

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Profile {
    version: u32,
    routing_layout: u64,
    counts: Vec<Vec<u32>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    host_counts: Option<Vec<Vec<u32>>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    placement: Option<Vec<ExpertLayerPlacement>>,
}

impl Profile {
    pub(super) fn cache_profile(&self) -> RoutedCacheProfile<'_> {
        RoutedCacheProfile {
            counts: Some(&self.counts),
            placement: self.placement.as_deref(),
            ..Default::default()
        }
    }

    pub(super) fn host_counts(&self) -> &[Vec<u32>] {
        self.host_counts.as_deref().unwrap_or(&self.counts)
    }
}

fn valid_counts(counts: &[Vec<u32>]) -> bool {
    counts.len() == LAYERS && counts.iter().all(|layer| layer.len() == EXPERTS)
}

fn routing_layout(model: &Gguf) -> io::Result<u64> {
    // This is a layout compatibility check, not a fingerprint of the weight data.
    let mut hash = 0xcbf29ce484222325_u64;
    let mut hash_bytes = |bytes: &[u8]| {
        for &byte in bytes {
            hash = (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3);
        }
    };
    if let Some(name) = model.metadata.get("general.name").and_then(Value::as_str) {
        hash_bytes(name.as_bytes());
    }
    for name in expert_tensor_names().into_iter().flatten() {
        let tensor = model.tensor(&name)?;
        hash_bytes(name.as_bytes());
        hash_bytes(&(tensor.kind as u32).to_le_bytes());
        for dimension in &tensor.dimensions {
            hash_bytes(&dimension.to_le_bytes());
        }
    }
    Ok(hash)
}

pub(super) fn read(model: &Gguf, path: &Path) -> io::Result<Profile> {
    let mut bytes = Vec::new();
    File::open(path)?
        .take(MAX_FILE_BYTES as u64 + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() > MAX_FILE_BYTES {
        return Err(invalid("routing profile exceeds 1 MiB"));
    }
    let profile: Profile = serde_json::from_slice(&bytes)?;
    if profile.version != VERSION
        || profile.routing_layout != routing_layout(model)?
        || !valid_counts(&profile.counts)
        || profile
            .host_counts
            .as_deref()
            .is_some_and(|counts| !valid_counts(counts))
    {
        return Err(invalid("routing profile does not match the model layout"));
    }
    Ok(profile)
}

pub(super) fn write(model: &Gguf, path: &Path, counts: Vec<Vec<u32>>) -> io::Result<()> {
    let profile = Profile {
        version: VERSION,
        routing_layout: routing_layout(model)?,
        counts,
        host_counts: None,
        placement: None,
    };
    let mut bytes = serde_json::to_vec(&profile)?;
    bytes.push(b'\n');
    OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(path)?
        .write_all(&bytes)
}
