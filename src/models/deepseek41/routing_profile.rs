use std::{
    fs::{File, OpenOptions},
    io::{self, Read, Write},
    os::unix::fs::OpenOptionsExt,
    path::Path,
};

use serde::{Deserialize, Serialize};

use super::{EXPERTS, LAYERS, expert_tensor_names, invalid};
use crate::gguf::{Gguf, Value};
use crate::models::config::HAYASE_1214;
use crate::packed_gpu::{ExpertLayerPlacement, RoutedCacheProfile};

const VERSION: u32 = 1;

// Each little-endian u16 identifies an expert in the low 15 bits.
// Bit 15 selects the intermediate (1/4) step before the final 1/8.
// All 40 layers have a final step, and 26 also have an intermediate one.
#[cfg(feature = "cuda")]
pub(super) const IQ1_S_STEPS: &[u8; 2 * (LAYERS + 26) * EXPERTS] =
    include_bytes!("hayase-1214-iq1-s.steps");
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
    #[serde(skip)]
    global_order: Option<Vec<(usize, usize)>>,
}

impl Profile {
    pub(super) fn cache_profile(&self) -> RoutedCacheProfile<'_> {
        RoutedCacheProfile {
            counts: Some(&self.counts),
            placement: self.placement.as_deref(),
            global_order: self.global_order.as_deref(),
            ..Default::default()
        }
    }

    pub(super) fn coldest(&self, count: usize) -> ColdExperts {
        let mut mask = vec![[false; EXPERTS]; LAYERS];
        for (row, counts) in mask.iter_mut().zip(&self.counts) {
            let mut ids = std::array::from_fn::<_, EXPERTS, _>(|id| id);
            // Prefer lower IDs for placement when frequencies tie.
            ids.sort_unstable_by_key(|&id| (counts[id], std::cmp::Reverse(id)));
            for &id in &ids[..count] {
                row[id] = true;
            }
        }
        ColdExperts(mask)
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

fn read_bytes(path: &Path) -> io::Result<Vec<u8>> {
    let mut bytes = Vec::new();
    File::open(path)?
        .take(MAX_FILE_BYTES as u64 + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() > MAX_FILE_BYTES {
        return Err(invalid("routing profile exceeds 1 MiB"));
    }
    Ok(bytes)
}

pub(super) fn read(model: &Gguf, path: &Path) -> io::Result<Profile> {
    let layout = routing_layout(model)?;
    if path == Path::new(HAYASE_1214) {
        return strata_profile(include_bytes!("hayase-1214.bin"), layout);
    }
    #[cfg(feature = "cuda")]
    if path == Path::new(crate::models::config::IQ1_S_PROFILE) {
        return strata_profile(include_bytes!("hayase-1214-iq1-s.bin"), layout);
    }
    if path == Path::new("builtin:strata-ds") {
        return strata_profile(include_bytes!("strata/expert-profile.bin"), layout);
    }
    let bytes = read_bytes(path)?;
    if bytes.starts_with(b"STRP") {
        return strata_profile(&bytes, layout);
    }
    parse(&bytes, layout)
}

// STRP v1 stores both a permutation and its inverse. The scores below encode
// order only; never use them as observed counts for frequency-based prediction.
fn strata_profile(bytes: &[u8], layout: u64) -> io::Result<Profile> {
    const N: usize = LAYERS * EXPERTS;
    let error = || invalid("invalid STRP v1 ranking");
    if bytes.len() != 24 + 8 * N || &bytes[..4] != b"STRP" {
        return Err(error());
    }
    let word =
        |offset: usize| u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap()) as usize;
    if [word(4), word(8), word(12), word(16), word(20)] != [1, LAYERS, EXPERTS, N, N] {
        return Err(error());
    }
    let mut order = Vec::with_capacity(N);
    let mut counts = vec![vec![0; EXPERTS]; LAYERS];
    for rank in 0..N {
        let pair = word(24 + 4 * rank);
        let (layer, expert) = (pair & 0xffff, pair >> 16);
        if layer >= LAYERS
            || expert >= EXPERTS
            || word(24 + 4 * (N + layer * EXPERTS + expert)) != rank
        {
            return Err(error());
        }
        order.push((layer, expert));
        counts[layer][expert] = (N - rank) as u32;
    }
    Ok(Profile {
        version: VERSION,
        routing_layout: layout,
        counts,
        host_counts: None,
        placement: None,
        global_order: Some(order),
    })
}

pub(super) struct ColdExperts(Vec<[bool; EXPERTS]>);

pub(super) enum VerificationFilter {
    Replace(usize, ColdExperts),
    AfterTail(ColdExperts),
}

impl ColdExperts {
    pub(super) fn read_map(path: &Path) -> io::Result<Self> {
        #[cfg(feature = "hip")]
        if path == Path::new(HAYASE_1214) {
            return Self::parse_map(include_bytes!("hayase-1214-cold.json"));
        }
        Self::parse_map(&read_bytes(path)?)
    }

    fn parse_map(bytes: &[u8]) -> io::Result<Self> {
        let rows: Vec<Vec<usize>> = serde_json::from_slice(bytes)?;
        if rows.len() != LAYERS {
            return Err(invalid("DSpark cold map requires one row per layer"));
        }
        let mut mask = vec![[false; EXPERTS]; LAYERS];
        for (row, ids) in mask.iter_mut().zip(rows) {
            for id in ids {
                if id >= EXPERTS || row[id] {
                    return Err(invalid("duplicate or out-of-range DSpark cold expert"));
                }
                row[id] = true;
            }
        }
        Ok(Self(mask))
    }

    pub(super) fn layer(&self, layer: usize) -> &[bool; EXPERTS] {
        &self.0[layer]
    }
}

pub(super) fn import(model: &Gguf, input: &Path, output: &Path) -> io::Result<()> {
    let counts = parse_counts(&read_bytes(input)?)?;
    write(model, output, counts)
}

fn parse_counts(bytes: &[u8]) -> io::Result<Vec<Vec<u32>>> {
    let text = std::str::from_utf8(bytes).map_err(|_| invalid("expert counts must be UTF-8"))?;
    let mut counts = vec![Vec::new(); LAYERS];
    for (line, row) in text.lines().enumerate() {
        let mut fields = row.split_ascii_whitespace();
        let Some(id) = fields.next() else { continue };
        let error = || {
            invalid(format!(
                "expected a unique layer ID (0..{LAYERS}) and {EXPERTS} unsigned counts on line {}",
                line + 1
            ))
        };
        let layer = id.parse::<usize>().map_err(|_| error())?;
        let values = counts
            .get_mut(layer)
            .filter(|v| v.is_empty())
            .ok_or_else(error)?;
        values.reserve(EXPERTS);
        for _ in 0..EXPERTS {
            values.push(
                fields
                    .next()
                    .ok_or_else(error)?
                    .parse::<u32>()
                    .map_err(|_| error())?,
            );
        }
        if fields.next().is_some() {
            return Err(error());
        }
    }
    if let Some(layer) = counts.iter().position(Vec::is_empty) {
        return Err(invalid(format!("missing expert counts for layer {layer}")));
    }
    Ok(counts)
}

fn parse(bytes: &[u8], layout: u64) -> io::Result<Profile> {
    let profile: Profile = serde_json::from_slice(bytes)?;
    if profile.version != VERSION
        || profile.routing_layout != layout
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
        global_order: None,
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

#[test]
fn cold_map_checks_each_layer() {
    let parse = |v: &[Vec<usize>]| ColdExperts::parse_map(&serde_json::to_vec(v).unwrap());
    let mut rows = vec![(0..64).collect::<Vec<_>>(); LAYERS];
    rows[1][0] = EXPERTS - 1;
    let map = parse(&rows).unwrap();
    assert!(map.layer(0)[0] && !map.layer(1)[0] && map.layer(1)[EXPERTS - 1]);
    assert!(parse(&rows[1..]).is_err());
    for id in [1, EXPERTS] {
        rows[1][0] = id;
        assert!(parse(&rows).is_err());
    }
    rows[1].clear();
    rows[2] = (0..101).collect();
    let map = parse(&rows).unwrap();
    assert!(map.layer(1).iter().all(|&flag| !flag));
    assert_eq!(map.layer(2).iter().filter(|&&flag| flag).count(), 101);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "hip")]
    #[test]
    fn shipped_cold_map_matches_the_six_domain_export() {
        let map = ColdExperts::read_map(Path::new(HAYASE_1214)).unwrap();
        let sizes = (0..LAYERS)
            .map(|l| map.layer(l).iter().filter(|&&cold| cold).count())
            .collect::<Vec<_>>();
        assert_eq!(sizes.iter().sum::<usize>(), 2571);
        assert_eq!(sizes.iter().min(), Some(&28));
        assert_eq!(sizes.iter().max(), Some(&107));
    }

    #[test]
    #[cfg(feature = "cuda")]
    fn shipped_reductions_decrease_and_cover_every_expert() {
        let mut remaining = vec![8; LAYERS * EXPERTS];
        for pair in IQ1_S_STEPS.chunks_exact(2) {
            let step = u16::from_le_bytes([pair[0], pair[1]]);
            let i = usize::from(step & 0x7fff);
            let keep = 1 + (step >> 15);
            assert!(keep < remaining[i]);
            remaining[i] = keep;
        }
        assert!(remaining.iter().all(|&k| k == 1));
    }

    #[test]
    fn shipped_ranking_is_complete_and_consistent() {
        check_ranking(include_bytes!("strata/expert-profile.bin"));
        check_ranking(include_bytes!("hayase-1214.bin"));
        #[cfg(feature = "cuda")]
        check_ranking(include_bytes!("hayase-1214-iq1-s.bin"));
    }

    fn check_ranking(bytes: &[u8]) {
        let mut data = bytes.to_vec();
        let p = strata_profile(&data, 7).unwrap();
        let order = p.cache_profile().global_order.unwrap();
        assert_eq!(order.len(), 15360);
        for (i, &(l, e)) in order.iter().enumerate() {
            assert_eq!(p.host_counts()[l][e] as usize, order.len() - i);
        }
        data.copy_within(24..28, 28);
        assert!(strata_profile(&data, 7).is_err());
        assert!(strata_profile(&data[..23], 7).is_err());
    }

    fn table() -> String {
        (0..LAYERS)
            .rev()
            .map(|i| format!("{i}\t{i}{}\r\n", " 0".repeat(EXPERTS - 1)))
            .collect()
    }

    #[test]
    fn counts_rank_both_caches_and_json_remains_layout_checked() {
        let p = Profile {
            version: VERSION,
            routing_layout: 7,
            counts: parse_counts(table().as_bytes()).unwrap(),
            host_counts: None,
            placement: None,
            global_order: None,
        };
        assert_eq!(p.cache_profile().counts.unwrap()[3][0], 3);
        assert_eq!(p.host_counts()[LAYERS - 1][0], (LAYERS - 1) as u32);
        assert!(p.placement.is_none());
        let mask = p.coldest(2);
        assert!(mask.layer(1)[EXPERTS - 1] && mask.layer(1)[EXPERTS - 2]);
        assert_eq!(mask.layer(1).iter().filter(|&&v| v).count(), 2);
        assert!(!mask.layer(1)[0]);
        let json = serde_json::to_vec(&p).unwrap();
        assert!(parse(&json, 8).is_err());
        assert_eq!(parse(&json, 7).unwrap().counts, p.counts);
    }

    #[test]
    fn counts_reject_invalid_rows() {
        let t = table();
        let (_, rest) = t.split_once('\n').unwrap();
        assert!(parse_counts(rest.as_bytes()).is_err());
        for row in [
            "0 0",
            "40 0",
            "39 -1",
            "39 4294967296",
            "39 x",
            "39",
            "39 1 2",
        ] {
            let text = format!("{row}{}\n{rest}", " 0".repeat(EXPERTS - 1));
            assert!(parse_counts(text.as_bytes()).is_err());
        }
    }
}
