//! Offline labeled prefill. No prompts, token IDs or per-position traces in the output.
use super::{DeepSeek41, EXPERTS, LAYERS, TOP_EXPERTS, VOCAB, invalid};
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    fs::OpenOptions,
    io::{self, BufRead, Write},
    os::unix::fs::OpenOptionsExt,
    path::Path,
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Batch {
    ids: Vec<u32>,
    groups: Vec<u8>,
}

#[derive(Default, Clone, Serialize)]
struct Usage {
    ranks: [u64; TOP_EXPERTS],
    share: f64,
}

#[derive(Serialize)]
struct Group {
    tokens: u64,
    layers: Vec<Vec<Usage>>,
}

#[derive(Serialize)]
pub(super) struct Stats {
    version: u32,
    groups: BTreeMap<u8, Group>,
    #[serde(skip)]
    labels: Vec<u8>,
    #[serde(skip)]
    positions: [usize; LAYERS],
}

impl Stats {
    fn new() -> Self {
        Self {
            version: 1,
            groups: BTreeMap::new(),
            labels: Vec::new(),
            positions: [0; LAYERS],
        }
    }

    fn begin(&mut self, labels: Vec<u8>) -> io::Result<()> {
        for &key in &labels {
            if key >= 64 {
                return Err(invalid("expert stats group ID must be below 64"));
            }
            self.groups
                .entry(key)
                .or_insert_with(|| Group {
                    tokens: 0,
                    layers: vec![vec![Usage::default(); EXPERTS]; LAYERS],
                })
                .tokens += 1;
        }
        self.positions.fill(0);
        self.labels = labels;
        Ok(())
    }

    pub(super) fn record(&mut self, layer: usize, routes: &[(usize, f32)]) -> io::Result<()> {
        let pos = &mut self.positions[layer];
        let label = self
            .labels
            .get(*pos)
            .ok_or_else(|| invalid("too many routed positions"))?;
        let row = &mut self.groups.get_mut(label).unwrap().layers[layer];
        let sum: f64 = routes.iter().map(|r| f64::from(r.1)).sum();
        if routes.len() != TOP_EXPERTS || !sum.is_finite() || sum <= 0.0 {
            return Err(invalid("invalid route for expert stats"));
        }
        for (rank, &(id, weight)) in routes.iter().enumerate() {
            row[id].ranks[rank] += 1;
            row[id].share += f64::from(weight) / sum;
        }
        *pos += 1;
        Ok(())
    }
}

pub(super) fn collect(engine: &mut DeepSeek41<'_>, path: &Path, context: usize) -> io::Result<()> {
    if path.try_exists()? {
        return Err(io::Error::other("expert stats destination already exists"));
    }
    engine.routing_stats = Some(Stats::new());
    let start = std::time::Instant::now();
    let mut total = 0usize;
    for line in io::stdin().lock().lines() {
        let batch: Batch = serde_json::from_str(&line?)?;
        let n = batch.ids.len();
        if n < 2
            || n > context
            || n > engine.prefill_capacity()
            || batch.groups.len() != n
            || batch.ids.iter().any(|&id| id as usize >= VOCAB)
        {
            return Err(invalid(
                "expected aligned expert stats IDs and groups within one prefill chunk",
            ));
        }
        engine.reset_sequence();
        engine.routing_stats.as_mut().unwrap().begin(batch.groups)?;
        engine.prefill_chunk(&batch.ids, false)?;
        if engine.routing_stats.as_ref().unwrap().positions != [n; LAYERS] {
            return Err(invalid("incomplete routing stats, all layers required"));
        }
        total = total
            .checked_add(n)
            .ok_or_else(|| invalid("stats token count overflow"))?;
        eprintln!(
            "expert-stats tokens={total} seconds={:.3}",
            start.elapsed().as_secs_f64()
        );
    }
    if total == 0 {
        return Err(invalid("empty expert stats input"));
    }
    let mut out = io::BufWriter::new(
        OpenOptions::new()
            .create_new(true)
            .write(true)
            .mode(0o600)
            .open(path)?,
    );
    serde_json::to_writer(&mut out, &engine.routing_stats.take().unwrap())?;
    out.flush()
}

#[test]
fn group_rank_and_weight_are_per_layer() {
    let mut stats = Stats::new();
    stats.begin(vec![1, 2]).unwrap();
    let routes = [(3, 2.), (0, 1.), (4, 1.), (2, 1.), (1, 1.), (5, 2.)];
    stats.record(1, &routes).unwrap();
    stats.record(0, &routes).unwrap();
    stats.record(0, &routes).unwrap();
    assert!(stats.record(0, &routes).is_err());
    assert_eq!(stats.groups[&1].layers[1][3].share, 0.25);
    assert_eq!(stats.groups[&2].layers[0][5].ranks, [0, 0, 0, 0, 0, 1]);
    assert_eq!(stats.groups[&2].layers[1][5].share, 0.);
}
