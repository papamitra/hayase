//! Resolve DS4.1 presets before loading the tokenizer, model or GPU.
//! Feed the canonical options through the same runtime checks as legacy invocations.
use std::{collections::BTreeMap, ffi::OsString, fs, path::Path};
use toml::{Table, Value};

pub(super) const UD_IQ1_S_SHARD: &str = "DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00001-of-00005.gguf";

#[cfg(feature = "hip")]
const UD_IQ2_XXS_SHARD: &str = "DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-00006.gguf";

#[cfg(feature = "hip")]
pub(super) fn use_aql_pairs(path: &Path, setting: Option<&str>) -> bool {
    path.file_name().and_then(|name| name.to_str()) == Some(UD_IQ2_XXS_SHARD)
        && matches!(setting, None | Some("1"))
}

#[cfg(feature = "hip")]
pub(super) fn use_index_windows(path: &Path, setting: Option<&str>) -> bool {
    match setting {
        Some(value) => value == "1",
        None => matches!(
            path.file_name().and_then(|name| name.to_str()),
            Some(UD_IQ1_S_SHARD | UD_IQ2_XXS_SHARD)
        ),
    }
}

type Result<T> = std::result::Result<T, String>;
type Settings = BTreeMap<&'static str, Value>;

#[derive(Clone, Copy, Default)]
pub(super) enum BosPolicy {
    #[default]
    Model,
    Space,
    Omit,
}

impl BosPolicy {
    pub(super) fn parse(value: &str) -> Option<Self> {
        match value {
            "model" => Some(Self::Model),
            "space" => Some(Self::Space),
            "omit" => Some(Self::Omit),
            _ => None,
        }
    }

    #[cfg(any(test, feature = "hip", feature = "cuda"))]
    pub(super) fn start(self, bos: u32) -> Vec<u32> {
        // A standalone ASCII space in the DeepSeek V4.1 vocabulary.
        // Insert its ID separately so it cannot merge with the next token.
        const SPACE: u32 = 223;
        match self {
            Self::Model => vec![bos],
            Self::Space => vec![SPACE],
            Self::Omit => Vec::new(),
        }
    }
}

#[derive(Clone, Copy)]
enum Kind {
    Switch(bool), // one-sided flag and its default
    Toggle,       // both spellings, backend default if omitted
    Number(i64, i64),
    Fraction(f64),
    Text,
}
use Kind::*;
const SSD_COVERAGE: &str = "engine.ssd_skip_coverage_pct";
const COLD_MAP: &str = "paths.dspark_cold_map";
pub(super) const HAYASE_1214: &str = "builtin:hayase-1214";
pub(super) const IQ1_S_PROFILE: &str = "builtin:hayase-1214-iq1-s";
const MIB: Kind = Number(0, (usize::MAX >> 20) as i64);
pub(super) const DEFAULT_TAIL_SKIP_W: f64 = if cfg!(feature = "hip") { 0.02 } else { 0.0 };
pub(super) const MAX_PREFILL_CHUNK: usize = 16384;
pub(super) fn valid_prefill_chunk(n: usize) -> bool {
    (1..=128).contains(&n) || (n <= MAX_PREFILL_CHUNK && n.is_power_of_two())
}
const OFF: Kind = Switch(false);
const ON: Kind = Switch(true);

// TOML key, CLI spelling without -- or no-, type. Paths and output size
// become positional arguments in the legacy interface.
const OPTIONS: &[(&str, &str, Kind)] = &[
    ("paths.model", "model", Text),
    ("paths.ple", "ple", Text),
    #[cfg(feature = "teacher-bench")]
    ("paths.teacher_dir", "teacher-dir", Text),
    ("paths.stream_json", "stream-json", Text),
    ("paths.uncensor", "uncensor", Text),
    (COLD_MAP, "dspark-cold-map", Text),
    ("paths.expert_profile", "expert-profile", Text),
    ("paths.expert_stats_out", "expert-stats-out", Text),
    ("paths.expert_profile_out", "expert-profile-out", Text),
    ("paths.expert_mirror", "expert-mirror", Text),
    ("paths.dspark", "dspark", Text),
    ("engine.max_tokens", "max-tokens", Number(1, 262144)),
    ("engine.context", "context", Number(128, 262144)),
    ("engine.bos_policy", "bos-policy", Text),
    (
        "engine.prefill_chunk",
        "prefill-chunk",
        Number(1, MAX_PREFILL_CHUNK as i64),
    ),
    ("engine.reuse_prefix", "reuse-prefix", OFF),
    ("engine.timing", "timing", OFF),
    ("engine.trace", "trace", OFF),
    ("engine.trace_content", "trace-content", OFF),
    ("engine.expert_mode", "expert-mode", Text),
    ("engine.prefill_experts", "prefill-experts", Number(1, 6)),
    ("engine.decode_experts", "decode-experts", Number(1, 6)),
    ("engine.ssd_tail_keep", "ssd-tail-keep", Number(0, 5)),
    ("engine.host_tail_keep", "host-tail-keep", Number(0, 5)),
    (SSD_COVERAGE, "ssd-skip-coverage-pct", Number(0, 100)),
    ("engine.tail_skip_w", "tail-skip-w", Fraction(0.15)),
    ("engine.max_cold_share", "max-cold-share", Fraction(0.15)),
    ("engine.disk_keep", "disk-keep", Number(1, 6)),
    ("engine.disk_skip_below", "disk-skip-below", Fraction(1.0)),
    ("engine.legacy_expert_q8", "legacy-expert-q8", OFF),
    ("cache.vram_mib", "vram-cache-mib", MIB),
    ("cache.vram_headroom_mib", "vram-headroom-mib", MIB),
    ("cache.adaptive_iq_mib", "adaptive-iq-mib", MIB),
    (
        "cache.host_headroom_mib",
        "host-headroom-mib",
        Number(9216, 1048576),
    ),
    (
        "cache.resident_exchange_slots",
        "resident-exchange-slots",
        Number(1, 384),
    ),
    ("cache.host_expert_mib", "host-expert-cache-mib", MIB),
    (
        "cache.host_expert_file_pages",
        "host-expert-file-pages",
        OFF,
    ),
    ("cache.resident_experts_only", "resident-experts-only", OFF),
    ("cache.compact_cold_experts", "compact-cold-experts", OFF),
    ("io.expert_io_stats", "expert-io-stats", OFF),
    ("cache.warm_expert_cache", "warm-expert-cache", OFF),
    (
        "io.weight_read_threads",
        "weight-read-threads",
        Number(1, 32),
    ),
    ("io.expert_read_ahead", "expert-read-ahead", OFF),
    ("io.direct_expert_reads", "direct-expert-reads", OFF),
    ("io.io_uring", "io-uring", OFF),
    ("io.populate_host_pages", "populate-host-pages", OFF),
    ("io.prefetch_engram", "prefetch-engram", OFF),
    ("gpu.weight_copy_stream", "weight-copy-stream", OFF),
    ("gpu.router", "gpu-router", OFF),
    ("gpu.wave32_matvec", "wave32-matvec", Toggle),
    ("gpu.parallel_attention", "parallel-attention", OFF),
    ("gpu.group_attention_heads", "group-attention-heads", ON),
    ("gpu.resident_experts_first", "resident-experts-first", OFF),
    ("gpu.batch_resident_experts", "batch-resident-experts", OFF),
    ("gpu.fuse_expert_gate_up", "fuse-expert-gate-up", Toggle),
    (
        "gpu.grouped_attention_output",
        "grouped-attention-output",
        ON,
    ),
    ("gpu.q8_attention_output", "q8-attention-output", Toggle),
    ("gpu.q8_attention_input", "q8-attention-input", Toggle),
    ("gpu.bf16_residual_mix", "bf16-residual-mix", ON),
    ("gpu.q8_output_head", "q8-output-head", ON),
    ("gpu.split_q6_attention", "split-q6-attention", OFF),
    ("gpu.compact_q4", "compact-q4", OFF),
    ("gpu.q8_engram", "q8-engram", ON),
    ("gpu.paired_attention_input", "paired-attention-input", ON),
    ("gpu.fused_attention_input", "fused-attention-input", ON),
    ("gpu.chain_attention_input", "chain-attention-input", OFF),
    ("gpu.attention", "gpu-attention", Toggle),
    ("gpu.fp16_kv", "fp16-kv", Toggle),
    ("gpu.paired_attention", "paired-gpu-attention", OFF),
    ("gpu.tensor_core_prefill", "tensor-core-prefill", OFF),
    ("gpu.k_tensor_prefill", "k-tensor-prefill", OFF),
    ("gpu.tiled_attention", "tiled-gpu-attention", OFF),
    ("gpu.residual", "gpu-residual", OFF),
    ("gpu.residual_prefill", "gpu-residual-prefill", OFF),
    ("speculative.trigram_draft", "trigram-draft", OFF),
    ("speculative.adaptive_ngram", "adaptive-ngram", OFF),
    (
        "speculative.dspark_resident_only",
        "dspark-resident-only",
        OFF,
    ),
    ("speculative.auto_verify", "auto-verify", OFF),
    ("speculative.fast_verify", "fast-verify", OFF),
    ("speculative.cost_draft", "cost-draft", OFF),
    ("speculative.dspark_cumulative", "dspark-cumulative", OFF),
    ("speculative.dspark_gumbel", "dspark-gumbel", OFF),
    (
        "speculative.dspark_skip_lone_ssd",
        "dspark-skip-lone-ssd",
        OFF,
    ),
    ("cache.route_history", "route-history", OFF),
    ("io.layer_lookahead", "layer-lookahead", OFF),
    ("gpu.iq_reuse", "iq-reuse", OFF),
    ("gpu.wide_iq_gate", "wide-iq-gate", OFF),
    ("engine.cluster_index", "cluster-index", OFF),
    ("engine.adaptive_verification", "adaptive-verification", OFF),
    ("engine.sparse_prefill", "sparse-prefill", OFF),
    ("engine.prompt_skip", "prompt-skip", OFF),
    ("engine.skip_interior", "skip-interior", OFF),
    ("engine.rebuild_upper_cache", "rebuild-upper-cache", OFF),
    ("gpu.wmma_experts", "wmma-experts", OFF),
    ("gpu.wmma_dense", "wmma-dense", OFF),
    ("gpu.wmma_scores", "wmma-scores", OFF),
    ("gpu.wmma_index", "wmma-index", OFF),
    ("gpu.wmma_attention", "wmma-attention", OFF),
    ("gpu.fp16_index", "fp16-index", OFF),
    ("engine.cpu_expert", "cpu-expert", OFF),
    ("gpu.auto_expert_gemm", "auto-expert-gemm", OFF),
    ("speculative.ngram_draft", "ngram-draft", Number(0, 8)),
    ("speculative.dspark_cache_mib", "dspark-cache-mib", MIB),
    (
        "speculative.dspark_host_cache_mib",
        "dspark-host-cache-mib",
        MIB,
    ),
    (
        "speculative.dspark_confidence",
        "dspark-confidence",
        Fraction(1.0),
    ),
    (
        "speculative.dspark_skip_from",
        "dspark-skip-from",
        Number(1, 6),
    ),
    (
        "speculative.dspark_cold_count",
        "dspark-cold-count",
        Number(1, 383),
    ),
    ("speculative.dspark_width", "dspark-width", Number(1, 5)),
    (
        "speculative.dspark_backoff",
        "dspark-backoff",
        Number(0, 128),
    ),
];

fn set(values: &mut Settings, key: &'static str, kind: Kind, value: Value) -> Result<()> {
    let valid = match kind {
        Switch(_) | Toggle => value.is_bool(),
        Number(lo, hi) if key == SSD_COVERAGE && value.is_table() => {
            let table = value.as_table().unwrap();
            table.len() == 2
                && ["default", "with_cold_map"].iter().all(|k| {
                    table
                        .get(*k)
                        .and_then(Value::as_integer)
                        .is_some_and(|v| (lo..=hi).contains(&v))
                })
        }
        Number(lo, hi) => value.as_integer().is_some_and(|v| {
            (lo..=hi).contains(&v)
                && match key {
                    "engine.prefill_chunk" => valid_prefill_chunk(v as usize),
                    "cache.vram_headroom_mib" => v >= 256,
                    _ => true,
                }
        }),
        Fraction(max) => value
            .as_float()
            .or_else(|| value.as_integer().map(|v| v as f64))
            .is_some_and(|v| (0.0..=max).contains(&v)),
        Text => value.as_str().is_some_and(|s| {
            !s.is_empty()
                && !s.contains('\0')
                && (key != "engine.bos_policy" || BosPolicy::parse(s).is_some())
                && (key != "engine.expert_mode" || matches!(s, "q8" | "fp32" | "q8-skip-weakest"))
        }),
    };
    if !valid {
        return Err(format!("invalid type or value for {key}"));
    }
    values.insert(key, value);
    Ok(())
}

fn load(path: &Path, depth: usize, values: &mut Settings) -> Result<()> {
    if depth >= 8 {
        return Err("configuration inheritance cycle or more than 8 levels".into());
    }
    let text = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut doc = toml::from_str::<Table>(&text)
        .map_err(|e| format!("{}: {}", path.display(), e.message()))?;
    if let Some(parent) = doc.remove("extends") {
        let name = parent.as_str().ok_or("extends must be a TOML file name")?;
        let parent = if name == "auto" {
            machine_file()?
        } else {
            name
        };
        load(&path.with_file_name(parent), depth + 1, values)?;
    }
    for (group, section) in doc {
        if !OPTIONS
            .iter()
            .any(|(key, _, _)| key.split_once('.').unwrap().0 == group)
        {
            return Err(format!("unknown configuration section {group}"));
        }
        let Value::Table(fields) = section else {
            return Err(format!("expected [{group}]"));
        };
        for (field, value) in fields {
            let name = format!("{group}.{field}");
            let &(key, _, kind) = OPTIONS
                .iter()
                .find(|(k, _, _)| *k == name)
                .ok_or_else(|| format!("unknown configuration key {name}"))?;
            set(values, key, kind, value)?;
        }
    }
    Ok(())
}

fn machine_file() -> Result<&'static str> {
    if cfg!(feature = "hip") {
        Ok("r9700.toml")
    } else if cfg!(feature = "cuda") {
        Ok("gb10.toml")
    } else {
        Err("auto requires a HIP or CUDA build, or specify a TOML path".into())
    }
}

#[derive(Debug)]
pub(super) enum Action {
    Print(String),
    Run(Vec<OsString>),
}

pub(super) fn resolve(args: Vec<OsString>) -> Result<Action> {
    resolve_for(args, false)
}

pub(super) fn resolve_for(args: Vec<OsString>, server: bool) -> Result<Action> {
    let mut values = Settings::new();
    let mut configs = Vec::new();
    let mut overrides = Settings::new();
    let mut print = false;
    let mut command = "--ds41-batch".to_string();
    let mut tail = Vec::new();
    let mut args = args.into_iter();
    let next = |args: &mut std::vec::IntoIter<OsString>, flag: &str| {
        args.next()
            .and_then(|v| v.into_string().ok())
            .ok_or_else(|| format!("{flag} requires a UTF-8 value"))
    };
    while let Some(arg) = args.next() {
        let Some(flag) = arg.to_str().filter(|s| s.starts_with("--")) else {
            tail.push(arg);
            tail.extend(args);
            break;
        };
        match flag {
            "--" => {
                tail.extend(args);
                break;
            }
            "--print-config" => print = true,
            "--config" => configs.push(next(&mut args, flag)?),
            "--ds41" | "--ds41-text" | "--ds41-batch" => {
                command = flag.to_owned();
                set(
                    &mut overrides,
                    "paths.model",
                    Text,
                    Value::String(next(&mut args, flag)?),
                )?;
                let n = next(&mut args, flag)?
                    .parse()
                    .map_err(|_| "invalid output limit")?;
                set(
                    &mut overrides,
                    "engine.max_tokens",
                    Number(1, 262144),
                    Value::Integer(n),
                )?;
            }
            "--parallel-weight-reads" => {
                overrides
                    .entry("io.weight_read_threads")
                    .or_insert(Value::Integer(3));
            }
            "--q8-experts" => {
                overrides.insert("engine.expert_mode", Value::String("q8".into()));
            }
            _ => {
                let spelling = &flag[2..];
                let name = spelling.strip_prefix("no-").unwrap_or(spelling);
                let &(key, _, kind) = OPTIONS
                    .iter()
                    .find(|(_, f, _)| *f == name)
                    .ok_or_else(|| format!("unknown option {flag}"))?;
                let bad = || format!("invalid value for {flag}");
                let value = match kind {
                    Switch(_) | Toggle => Value::Boolean(name == spelling),
                    _ if name != spelling => return Err(format!("unknown option {flag}")),
                    Text => Value::String(next(&mut args, flag)?),
                    Number(..) => {
                        Value::Integer(next(&mut args, flag)?.parse().map_err(|_| bad())?)
                    }
                    Fraction(_) => Value::Float(next(&mut args, flag)?.parse().map_err(|_| bad())?),
                };
                set(&mut overrides, key, kind, value)?;
            }
        }
    }
    // Resolve after parsing so --model can appear on either side of --config.
    // Match only the published first shard: sparse prefill changes outputs.
    for name in configs {
        let path = if name == "auto" {
            let model = overrides
                .get("paths.model")
                .or_else(|| values.get("paths.model"));
            let shard = model
                .and_then(Value::as_str)
                .and_then(|s| Path::new(s).file_name());
            let preset = if cfg!(feature = "hip")
                && shard
                    == Some(std::ffi::OsStr::new(
                        "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-00001-of-00005.gguf",
                    )) {
                "r9700-gsq.toml"
            } else if cfg!(feature = "hip") && shard == Some(std::ffi::OsStr::new(UD_IQ1_S_SHARD)) {
                "r9700-ud-iq1-s.toml"
            } else {
                machine_file()?
            };
            Path::new("configs").join(preset)
        } else {
            name.into()
        };
        load(&path, 0, &mut values)?;
    }
    // A shared preset can request server sampling. Batch inference is greedy.
    // Keep explicit CLI overrides so invalid flags still reach validation.
    if !server && !print {
        values.remove("speculative.dspark_gumbel");
    }
    values.extend(overrides);
    if server {
        values
            .entry("engine.reuse_prefix")
            .or_insert(Value::Boolean(true));
    }
    let disk = defaults(&mut values)?;
    if values.contains_key("paths.expert_stats_out")
        && (server || command != "--ds41-batch" || !tail.is_empty())
    {
        return Err("expert_stats_out requires offline --ds41-batch with labeled stdin".into());
    }
    if print {
        return display(values, disk);
    }
    invocation(values, command, tail)
}

// Both TOML and the positional model CLI must reject invalid combinations
// before opening the model. A zero threshold explicitly disables this policy.
pub(super) fn disk_policy_active(
    keep: usize,
    share: Option<f32>,
    cached_q8: bool,
    legacy: bool,
) -> Result<bool> {
    if keep == 6 && share.is_some_and(|s| s > 0.) {
        return Err("disk_skip_below requires disk_keep from 1 to 5".into());
    }
    let active = keep < 6 && share != Some(0.);
    if active && (!cached_q8 || legacy) {
        return Err("disk_keep requires cached Q8 without max_cold_share".into());
    }
    Ok(active)
}

pub(super) fn validate_cold_policy(
    rank: bool,
    count: bool,
    profile: bool,
    dspark: bool,
    map: bool,
    ranked: bool,
) -> Result<()> {
    if map && (rank || count || !dspark || !ranked || !profile) {
        return Err("--dspark-cold-map requires --dspark, --expert-profile, positive --ssd-tail-keep and six decode routes, and conflicts with --dspark-skip-from and --dspark-cold-count".into());
    }
    if !rank && !count {
        return Ok(());
    }
    if !(rank && count && profile && dspark) {
        return Err("DSpark expert filtering requires --dspark-skip-from, --dspark-cold-count, --expert-profile and --dspark".into());
    }
    Ok(())
}

fn fraction(value: &Value) -> f64 {
    value
        .as_float()
        .unwrap_or_else(|| value.as_integer().unwrap() as f64)
}

fn defaults(values: &mut Settings) -> Result<bool> {
    let rank = values.contains_key("speculative.dspark_skip_from");
    let count = values.contains_key("speculative.dspark_cold_count");
    let dspark = values.contains_key("paths.dspark");
    let ranked = values
        .get("engine.ssd_tail_keep")
        .and_then(Value::as_integer)
        .unwrap_or(0)
        > 0
        && values
            .get("engine.decode_experts")
            .and_then(Value::as_integer)
            .unwrap_or(6)
            == 6;
    // An inherited auto map follows the selected profile. Explicit maps
    // still go through validation, even with a conflicting routing policy.
    match values.get(COLD_MAP).and_then(Value::as_str) {
        Some("auto")
            if dspark
                && ranked
                && !rank
                && !count
                && values.get("paths.expert_profile").and_then(Value::as_str)
                    == Some(HAYASE_1214) =>
        {
            values.insert(COLD_MAP, Value::String(HAYASE_1214.into()));
        }
        Some("auto" | "none") => {
            values.remove(COLD_MAP);
        }
        _ => {}
    }
    validate_cold_policy(
        rank,
        count,
        values.contains_key("paths.expert_profile"),
        dspark,
        values.contains_key(COLD_MAP),
        ranked,
    )?;
    // Resolve after inheritance and CLI overrides. The engine and --print-config
    // both receive the selected integer, including when the map is a CLI path.
    if let Some(Value::Table(pair)) = values.get(SSD_COVERAGE) {
        let field = if values.contains_key(COLD_MAP) {
            "with_cold_map"
        } else {
            "default"
        };
        values.insert(SSD_COVERAGE, pair[field].clone());
    }
    values
        .entry("engine.bos_policy")
        .or_insert_with(|| Value::String("model".into()));
    // Switch defaults in OPTIONS describe the positional CLI. Resolve TOML
    // defaults separately so invocation() emits the switches it needs.
    let context = values
        .entry("engine.context")
        .or_insert(Value::Integer(262144))
        .as_integer()
        .unwrap();
    values
        .entry("engine.max_tokens")
        .or_insert(Value::Integer(context.min(16384)));
    let attention = values.get("gpu.attention").and_then(Value::as_bool) != Some(false);
    let fp16_kv = values.get("gpu.fp16_kv").and_then(Value::as_bool) != Some(false);
    let cached = values.get("cache.vram_mib").and_then(Value::as_integer);
    let quantized = cached != Some(0)
        && values.get("engine.expert_mode").and_then(Value::as_str) != Some("fp32");
    for (key, enabled) in [
        ("gpu.router", true),
        ("gpu.weight_copy_stream", true),
        ("gpu.paired_attention", attention),
        ("gpu.tiled_attention", attention && fp16_kv),
        ("gpu.residual", attention && quantized),
        ("gpu.batch_resident_experts", quantized && cached.is_some()),
    ] {
        values.entry(key).or_insert(Value::Boolean(enabled));
    }
    for &(key, _, kind) in OPTIONS {
        if let Switch(default) = kind {
            values.entry(key).or_insert(Value::Boolean(default));
        }
    }
    if values["cache.compact_cold_experts"].as_bool() == Some(true)
        && (values["cache.resident_experts_only"].as_bool() != Some(true)
            || values.get("paths.expert_profile").and_then(Value::as_str) != Some(IQ1_S_PROFILE))
    {
        return Err(
            "compact_cold_experts requires resident_experts_only and the GB10 IQ1_S profile".into(),
        );
    }
    let adaptive = values["speculative.adaptive_ngram"].as_bool() == Some(true);
    let trigram = values["speculative.trigram_draft"].as_bool() == Some(true);
    if adaptive && trigram {
        return Err("trigram_draft conflicts with adaptive_ngram".into());
    }
    for (key, n) in [
        ("engine.prefill_experts", 6),
        ("engine.decode_experts", 6),
        ("engine.disk_keep", 6),
        (SSD_COVERAGE, 0),
        ("engine.ssd_tail_keep", 0),
        ("engine.host_tail_keep", 0),
        ("engine.prefill_chunk", 1),
        (
            "speculative.ngram_draft",
            if adaptive || trigram { 5 } else { 0 },
        ),
    ] {
        values.entry(key).or_insert(Value::Integer(n));
    }
    let q8 = values
        .get("engine.expert_mode")
        .and_then(Value::as_str)
        .unwrap_or("q8")
        == "q8"
        && values.get("cache.vram_mib").and_then(Value::as_integer) != Some(0);
    let adaptive = values["engine.adaptive_verification"].as_bool() == Some(true);
    let lone = values["speculative.dspark_skip_lone_ssd"].as_bool() == Some(true);
    if adaptive && lone {
        return Err("dspark_skip_lone_ssd conflicts with adaptive_verification".into());
    }
    if (adaptive || lone)
        && (values["engine.ssd_tail_keep"].as_integer() == Some(0)
            || values["engine.decode_experts"].as_integer() != Some(6)
            || values.contains_key("speculative.dspark_skip_from")
            || !values.contains_key("paths.dspark"))
    {
        return Err(
            "adaptive_verification and dspark_skip_lone_ssd require DSpark and ranked tail routing with six experts".into(),
        );
    }
    if values["engine.sparse_prefill"].as_bool() == Some(true)
        && (!q8
            || values["engine.prefill_experts"].as_integer() != Some(6)
            || values["engine.disk_keep"].as_integer() != Some(6)
            || values["engine.prefill_chunk"].as_integer().unwrap_or(0) < 512
            || values["gpu.router"].as_bool() != Some(true)
            || values["gpu.residual"].as_bool() != Some(true)
            || values.contains_key("paths.expert_stats_out")
            || values.contains_key("engine.max_cold_share"))
    {
        return Err("sparse_prefill requires batched Q8, GPU routing and residuals, six routes, and no other prompt filtering or expert statistics".into());
    }
    if values.contains_key("paths.expert_stats_out")
        && (!q8
            || values["cache.resident_experts_only"].as_bool() == Some(true)
            || [
                "paths.stream_json",
                "paths.expert_profile_out",
                "paths.dspark",
                "paths.teacher_dir",
                "engine.max_cold_share",
            ]
            .iter()
            .any(|k| values.contains_key(k))
            || values["engine.prompt_skip"].as_bool() == Some(true)
            || values["speculative.ngram_draft"].as_integer() != Some(0)
            || values["engine.prefill_chunk"].as_integer() == Some(1)
            || values["engine.prefill_experts"].as_integer() != Some(6)
            || values["engine.disk_keep"].as_integer() != Some(6))
    {
        return Err("expert_stats_out requires batched full Q8 prefill without prompt_skip, speculation, streaming or other profiling outputs".into());
    }
    if values["engine.prefill_experts"].as_integer() != Some(6)
        && (!q8 || values.contains_key("engine.max_cold_share"))
    {
        return Err("prefill_experts below 6 requires cached Q8 without max_cold_share".into());
    }
    if values.get("gpu.wide_iq_gate").and_then(Value::as_bool) == Some(true)
        && values.get("gpu.wmma_experts").and_then(Value::as_bool) != Some(true)
    {
        return Err("wide_iq_gate requires wmma_experts".into());
    }
    if values.get("engine.skip_interior").and_then(Value::as_bool) == Some(true)
        && values.get("engine.prompt_skip").and_then(Value::as_bool) != Some(true)
    {
        return Err("skip_interior requires prompt_skip".into());
    }
    if values
        .get("engine.rebuild_upper_cache")
        .and_then(Value::as_bool)
        == Some(true)
        && values.get("engine.prompt_skip").and_then(Value::as_bool) != Some(true)
    {
        return Err("rebuild_upper_cache requires prompt_skip".into());
    }
    let legacy = values.contains_key("engine.max_cold_share");
    let disk = values["engine.ssd_tail_keep"].as_integer().unwrap_or(0);
    let host = values["engine.host_tail_keep"].as_integer().unwrap_or(0);
    if host > 0 && !(1..=host).contains(&disk) {
        return Err("host_tail_keep requires 1 <= ssd_tail_keep <= host_tail_keep".into());
    }
    if disk == 0 && values["engine.decode_experts"].as_integer() != Some(6) {
        return Err("decode_experts below 6 requires ssd_tail_keep".into());
    }
    if disk == 0 && values[SSD_COVERAGE].as_integer().unwrap() > 0 {
        return Err("ssd_skip_coverage_pct requires ssd_tail_keep".into());
    }
    let keep = values["engine.disk_keep"].as_integer().unwrap() as usize;
    let share = values
        .get("engine.disk_skip_below")
        .map(|v| fraction(v) as f32);
    let cold = values
        .get("engine.max_cold_share")
        .is_some_and(|v| fraction(v) > 0.);
    let prompt_ranked = disk_policy_active(keep, share, q8, cold)?;
    if prompt_ranked && share.is_none() {
        values.insert("engine.disk_skip_below", Value::Float(1.0));
    }
    let ranked = disk > 0;
    if ranked
        && (!q8
            || legacy
            || values["gpu.residual"].as_bool() != Some(true)
                && values["gpu.residual_prefill"].as_bool() != Some(true)
                && values["gpu.tensor_core_prefill"].as_bool() != Some(true))
    {
        return Err("ssd_tail_keep requires cached Q8, GPU residual and no max_cold_share".into());
    }
    let tail = values.entry("engine.tail_skip_w").or_insert(Value::Float(
        if q8 && !legacy && !ranked && !prompt_ranked {
            DEFAULT_TAIL_SKIP_W
        } else {
            0.0
        },
    ));
    if fraction(tail) > 0. && (!q8 || legacy || ranked || prompt_ranked) {
        return Err("tail_skip_w requires cached Q8 without max_cold_share or rank pruning".into());
    }
    if values["gpu.wmma_attention"].as_bool() == Some(true) {
        values.insert("gpu.tiled_attention", Value::Boolean(true));
    }
    if values["gpu.tensor_core_prefill"].as_bool() == Some(true) {
        values.insert("gpu.residual_prefill", Value::Boolean(true));
        values.insert("gpu.paired_attention", Value::Boolean(true));
    }
    if values["gpu.residual_prefill"].as_bool() == Some(true) {
        values.insert("gpu.residual", Value::Boolean(true));
    }
    if values["engine.trace_content"].as_bool() == Some(true) {
        values.insert("engine.trace", Value::Boolean(true));
    }
    if values["io.direct_expert_reads"].as_bool() == Some(true) {
        values
            .entry("io.weight_read_threads")
            .or_insert(Value::Integer(3));
    }
    if matches!(values.get("engine.max_tokens"), Some(Value::Integer(n)) if *n > values["engine.context"].as_integer().unwrap())
    {
        return Err("max_tokens exceeds context".into());
    }
    Ok(prompt_ranked)
}

fn display(values: Settings, disk: bool) -> Result<Action> {
    // Comments keep the printed TOML reusable without adding read-only keys.
    let scope = if values["engine.ssd_tail_keep"].as_integer() != Some(0) {
        "ssd_tail_keep"
    } else if disk {
        "disk_keep"
    } else if values
        .get("engine.max_cold_share")
        .is_some_and(|v| fraction(v) > 0.)
    {
        "max_cold_share"
    } else if fraction(&values["engine.tail_skip_w"]) > 0. {
        "tail_skip_w"
    } else {
        "off"
    };
    let mut table = Table::new();
    for (key, value) in values {
        let (group, name) = key.split_once('.').unwrap();
        table
            .entry(group)
            .or_insert_with(|| Value::Table(Table::new()))
            .as_table_mut()
            .unwrap()
            .insert(name.into(), value);
    }
    let settings = toml::to_string_pretty(&table).map_err(|e| e.to_string())?;
    let prompt = if disk { "original router rank" } else { "off" };
    Ok(Action::Print(format!(
        "# Multi-token prefill disk_keep: {prompt}\n# Single token and verification: {scope}\n{settings}"
    )))
}
fn invocation(mut values: Settings, command: String, tail: Vec<OsString>) -> Result<Action> {
    let model = values
        .remove("paths.model")
        .ok_or("set paths.model or pass --model PATH")?;
    let limit = values
        .remove("engine.max_tokens")
        .ok_or("set engine.max_tokens or pass --max-tokens")?;
    let mut argv = vec![
        command.into(),
        model.as_str().unwrap().into(),
        limit.to_string().into(),
    ];
    for &(key, flag, kind) in OPTIONS {
        let Some(v) = values.get(key) else { continue };
        match v {
            Value::Boolean(b) if matches!(kind,Switch(default) if default==*b) => {}
            Value::Boolean(true) => argv.push(format!("--{flag}").into()),
            Value::Boolean(false) => argv.push(format!("--no-{flag}").into()),
            _ => {
                argv.push(format!("--{flag}").into());
                argv.push(
                    v.as_str()
                        .map(str::to_owned)
                        .unwrap_or_else(|| v.to_string())
                        .into(),
                );
            }
        }
    }
    argv.extend(tail);
    Ok(Action::Run(argv))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(args: &[&str]) -> Result<Action> {
        resolve(args.iter().map(OsString::from).collect())
    }

    fn printed(args: &[&str]) -> Table {
        let Action::Print(text) = run(args).unwrap() else {
            panic!("expected a dry run")
        };
        toml::from_str(&text).unwrap()
    }

    #[test]
    fn stats_require_full_offline_prefill() {
        let args = [
            "--print-config",
            "--expert-stats-out",
            "stats.json",
            "--prefill-chunk",
            "8192",
        ];
        assert!(run(&args).is_ok());
        assert!(resolve_for(args.iter().map(OsString::from).collect(), true).is_err());
        for extra in [
            &["--prompt-skip"][..],
            &["--dspark", "draft"],
            &["--prefill-experts", "4"],
            &["--expert-profile-out", "a"],
            &["--stream-json", "tok"],
        ] {
            assert!(run(&[&args[..], extra].concat()).is_err());
        }
    }

    #[test]
    fn conditional_coverage_validates_both_branches() {
        for fields in [
            "default=75",
            "default=75, with_cold_map=101",
            "default=-1, with_cold_map=80",
            "default=75, other=85",
            "default=75, with_cold_map=85, extra=1",
        ] {
            let doc: Table = toml::from_str(&format!("pct = {{{fields}}}")).unwrap();
            assert!(
                set(
                    &mut Settings::new(),
                    SSD_COVERAGE,
                    Number(0, 100),
                    doc["pct"].clone()
                )
                .is_err()
            );
        }
    }

    #[test]
    fn lone_ssd_filter_needs_ranked_verification_and_is_opt_in() {
        let defaults = [
            "--print-config",
            "--config",
            "configs/r9700.toml",
            "--dspark",
            "draft",
        ];
        assert_eq!(
            printed(&defaults)["speculative"]["dspark_skip_lone_ssd"].as_bool(),
            Some(false)
        );
        let args = [&defaults[..], &["--dspark-skip-lone-ssd"]].concat();
        assert_eq!(
            printed(&args)["speculative"]["dspark_skip_lone_ssd"].as_bool(),
            Some(true)
        );
        assert!(run(&[&args[..], &["--adaptive-verification"]].concat()).is_err());
        assert!(run(&["--print-config", "--dspark-skip-lone-ssd"]).is_err());
        assert!(
            run(&[
                "--print-config",
                "--dspark",
                "draft",
                "--dspark-skip-lone-ssd"
            ])
            .is_err()
        );
        let Action::Run(argv) = run(&[&args[1..], &["--model", "model"]].concat()).unwrap() else {
            panic!("expected run")
        };
        assert!(argv.iter().any(|a| a == "--dspark-skip-lone-ssd"));
    }

    #[test]
    fn r9700_auto_map_follows_the_final_dspark_settings() {
        for (preset, width) in [("configs/r9700.toml", 4), ("configs/r9700-sparse.toml", 3)] {
            let base = ["--config", preset, "--dspark", "draft"];
            let cfg = printed(&[&base[..], &["--print-config"]].concat());
            assert_eq!(cfg["paths"]["dspark_cold_map"].as_str(), Some(HAYASE_1214));
            let spec = &cfg["speculative"];
            assert_eq!(spec["dspark_width"].as_integer(), Some(width));
            assert_eq!(spec["dspark_cumulative"].as_bool(), Some(true));
            assert_eq!(spec["dspark_confidence"].as_float(), Some(0.35));
            assert_eq!(cfg["engine"]["host_tail_keep"].as_integer(), Some(5));
            assert_eq!(
                cfg["engine"]["ssd_skip_coverage_pct"].as_integer(),
                Some(85)
            );
            let Action::Run(args) = run(&[&base[..], &["--model", "m"]].concat()).unwrap() else {
                panic!()
            };
            assert!(
                args.windows(2)
                    .any(|a| a[0] == "--dspark-cold-map" && a[1] == HAYASE_1214)
            );
        }
        let base = ["--print-config", "--config", "configs/r9700.toml"];
        for extra in [
            &[][..],
            &["--dspark", "draft", "--dspark-cold-map", "none"],
            &["--dspark", "draft", "--expert-profile", "builtin:strata-ds"],
            &["--dspark", "draft", "--decode-experts", "5"],
            &[
                "--dspark",
                "draft",
                "--dspark-skip-from",
                "2",
                "--dspark-cold-count",
                "64",
            ],
        ] {
            let cfg = printed(&[&base[..], extra].concat());
            assert!(cfg["paths"].get("dspark_cold_map").is_none());
            assert_eq!(
                cfg["engine"]["ssd_skip_coverage_pct"].as_integer(),
                Some(75)
            );
        }
        let cfg = printed(&[
            "--dspark-cold-map",
            "other.json",
            "--config",
            "configs/r9700.toml",
            "--dspark",
            "draft",
            "--print-config",
        ]);
        assert_eq!(cfg["paths"]["dspark_cold_map"].as_str(), Some("other.json"));
    }

    #[test]
    fn r9700_verification_map_requires_ranked_dspark() {
        let mut args = vec![
            "--config",
            "configs/r9700.toml",
            "--print-config",
            "--dspark-cold-map",
            "map.json",
        ];
        assert!(run(&args).is_err());
        args.extend(["--dspark", "draft"]);
        let cfg = printed(&args);
        assert_eq!(
            cfg["engine"]["ssd_skip_coverage_pct"].as_integer(),
            Some(85)
        );
        let mut custom = args.clone();
        custom.extend(["--ssd-skip-coverage-pct", "60", "--dspark-width", "3"]);
        let custom = printed(&custom);
        assert_eq!(
            custom["engine"]["ssd_skip_coverage_pct"].as_integer(),
            Some(60)
        );
        assert_eq!(cfg["speculative"]["dspark_width"].as_integer(), Some(4));
        assert_eq!(custom["speculative"]["dspark_width"].as_integer(), Some(3));
        for pair in [
            ["--decode-experts", "5"],
            ["--dspark-skip-from", "2"],
            ["--dspark-cold-count", "64"],
        ] {
            let mut invalid = args.clone();
            invalid.extend(pair);
            assert!(run(&invalid).is_err());
        }
    }

    #[test]
    fn cold_policy_requires_profile_rank_count_and_dspark() {
        let mut args = vec![
            "--print-config",
            "--dspark",
            "draft",
            "--dspark-skip-from",
            "4",
            "--dspark-cold-count",
            "64",
        ];
        assert!(run(&args).is_err());
        args.extend(["--expert-profile", "profile.json"]);
        assert!(run(&args).is_ok());
        for i in [1, 3, 5, 7] {
            let mut incomplete = args.clone();
            incomplete.drain(i..i + 2);
            assert!(run(&incomplete).is_err());
        }
        for (i, bad) in [(4, "0"), (4, "7"), (6, "0"), (6, "384")] {
            let mut invalid = args.clone();
            invalid[i] = bad;
            assert!(run(&invalid).is_err());
        }
    }

    #[test]
    fn trigram_draft_is_opt_in() {
        let spec = |args: &[&str]| printed(args)["speculative"].clone();
        assert_eq!(
            spec(&["--print-config"])["ngram_draft"].as_integer(),
            Some(0)
        );
        let cfg = spec(&["--print-config", "--trigram-draft"]);
        assert_eq!(cfg["ngram_draft"].as_integer(), Some(5));
        assert_eq!(cfg["trigram_draft"].as_bool(), Some(true));
        assert_eq!(
            spec(&["--print-config", "--trigram-draft", "--ngram-draft", "2"])["ngram_draft"]
                .as_integer(),
            Some(2)
        );
        assert!(run(&["--print-config", "--trigram-draft", "--adaptive-ngram"]).is_err());
    }

    #[test]
    fn bos_policy_controls_only_the_automatic_prefix() {
        assert_eq!(BosPolicy::default().start(42), [42]);
        for (name, expected) in [
            ("model", &[42][..]),
            ("space", &[223][..]),
            ("omit", &[][..]),
        ] {
            let mut ids = BosPolicy::parse(name).unwrap().start(42);
            ids.extend([0, 128803]);
            assert_eq!(ids, [expected, &[0, 128803]].concat());
        }
        assert_eq!(
            printed(&["--print-config"])["engine"]["bos_policy"].as_str(),
            Some("model")
        );
        assert!(run(&["--print-config", "--bos-policy", "auto"]).is_err());
    }

    #[test]
    fn bos_policy_reaches_batch_and_server() {
        let file = std::env::temp_dir().join(format!("hayase-bos-{}.toml", std::process::id()));
        fs::File::create_new(&file).unwrap();
        fs::write(
            &file,
            "[paths]\nmodel='fake.gguf'\n[engine]\nmax_tokens=8\nbos_policy='space'\n",
        )
        .unwrap();
        for server in [false, true] {
            for expected in ["space", "omit"] {
                let mut args = vec!["--config".into(), file.clone().into_os_string()];
                if expected == "omit" {
                    args.extend(["--bos-policy".into(), "omit".into()]);
                }
                let Action::Run(argv) = resolve_for(args, server).unwrap() else {
                    panic!("expected model invocation")
                };
                assert!(argv.windows(2).any(|w| w == ["--bos-policy", expected]));
            }
        }
        fs::remove_file(file).unwrap();
    }

    #[test]
    fn sparse_prefill_requires_full_prompt_routes() {
        let args = [
            "--print-config",
            "--sparse-prefill",
            "--prefill-chunk",
            "8192",
        ];
        let config = printed(&args);
        assert_eq!(config["engine"]["sparse_prefill"].as_bool(), Some(true));
        for extra in [
            &["--prefill-experts", "4"][..],
            &["--disk-keep", "3"],
            &["--no-gpu-router"],
            &["--no-gpu-residual"],
        ] {
            let mut inputs = args.to_vec();
            inputs.extend_from_slice(extra);
            assert!(run(&inputs).is_err());
        }
        assert!(run(&["--print-config", "--sparse-prefill"]).is_err());
    }

    #[test]
    fn wide_iq_gate_requires_expert_wmma() {
        assert!(run(&["--print-config", "--wide-iq-gate", "--no-wmma-experts"]).is_err());
        let cfg = printed(&["--print-config", "--wmma-experts", "--wide-iq-gate"]);
        assert_eq!(cfg["gpu"]["wide_iq_gate"].as_bool(), Some(true));
    }

    #[test]
    fn rebuilding_upper_cache_requires_prompt_skip() {
        assert!(
            run(&[
                "--print-config",
                "--rebuild-upper-cache",
                "--no-prompt-skip"
            ])
            .is_err()
        );
        let cfg = printed(&["--print-config", "--prompt-skip", "--rebuild-upper-cache"]);
        assert_eq!(cfg["engine"]["rebuild_upper_cache"].as_bool(), Some(true));
        let cfg = printed(&["--print-config", "--prompt-skip", "--skip-interior"]);
        assert_ne!(
            cfg["engine"]
                .get("rebuild_upper_cache")
                .and_then(Value::as_bool),
            Some(true)
        );
    }

    #[test]
    fn interior_skip_requires_prompt_skip() {
        assert!(run(&["--print-config", "--skip-interior", "--no-prompt-skip"]).is_err());
        let args = ["--print-config", "--prompt-skip", "--skip-interior"];
        assert_eq!(
            printed(&args)["engine"]["skip_interior"].as_bool(),
            Some(true)
        );
        let off = printed(&["--print-config", "--no-skip-interior"]);
        assert_ne!(
            off["engine"].get("skip_interior").and_then(Value::as_bool),
            Some(true)
        );
    }

    #[test]
    fn sparse_preset_is_opt_in_and_uses_the_default_profile() {
        for (path, enabled) in [
            ("configs/r9700.toml", false),
            ("configs/r9700-sparse.toml", true),
        ] {
            let cfg = printed(&[
                "--print-config",
                "--config",
                path,
                "--dspark",
                "draft.gguf",
                "--dspark-cold-map",
                "cold.json",
            ]);
            assert_eq!(
                cfg["paths"]["expert_profile"].as_str(),
                Some("builtin:hayase-1214")
            );
            for (group, key) in [
                ("engine", "sparse_prefill"),
                ("engine", "adaptive_verification"),
                ("gpu", "wmma_scores"),
            ] {
                assert_eq!(
                    cfg[group]
                        .get(key)
                        .and_then(Value::as_bool)
                        .unwrap_or_default(),
                    enabled
                );
            }
            assert_eq!(
                cfg["cache"]
                    .get("host_headroom_mib")
                    .and_then(Value::as_integer),
                enabled.then_some(9216)
            );
        }
        assert!(run(&["--print-config", "--host-headroom-mib", "1"]).is_err());
        assert!(run(&["--print-config", "--adaptive-verification"]).is_err());
    }

    #[test]
    fn r9700_profiles_enable_route_history() {
        for file in [
            "configs/r9700.toml",
            "configs/r9700-quality.toml",
            "configs/gb10-quality.toml",
            "configs/gb10.toml",
        ] {
            let base = printed(&["--config", file, "--print-config"]);
            assert_eq!(
                base["cache"]["route_history"].as_bool(),
                Some(file == "configs/r9700.toml")
            );
            let enabled = printed(&[
                "--config",
                file,
                "--print-config",
                "--route-history",
                "--layer-lookahead",
                "--iq-reuse",
                "--cluster-index",
                "--cost-draft",
                "--adaptive-iq-mib",
                "512",
            ]);
            for (section, key) in [
                ("engine", "cluster_index"),
                ("io", "layer_lookahead"),
                ("speculative", "cost_draft"),
                ("gpu", "iq_reuse"),
            ] {
                assert_ne!(base[section].get(key).and_then(Value::as_bool), Some(true));
                assert_eq!(enabled[section][key].as_bool(), Some(true));
            }
            assert_eq!(
                base["cache"]
                    .get("adaptive_iq_mib")
                    .and_then(Value::as_integer)
                    .unwrap_or_default(),
                0
            );
            assert_eq!(enabled["cache"]["route_history"].as_bool(), Some(true));
            assert_eq!(enabled["cache"]["adaptive_iq_mib"].as_integer(), Some(512));
        }
    }

    #[test]
    fn r9700_host_cache_and_gumbel_are_scoped_to_default() {
        for (suffix, tuned) in [("", true), ("-quality", false)] {
            let path = format!("configs/r9700{suffix}.toml");
            let cfg = printed(&["--config", &path, "--print-config"]);
            assert_eq!(
                cfg["cache"]["host_expert_mib"].as_integer(),
                Some(if tuned { 103424 } else { 100352 })
            );
            for server in [false, true] {
                let args = ["--config", &path, "--model", "test", "--dspark", "draft"];
                let Action::Run(argv) =
                    resolve_for(args.map(OsString::from).into(), server).unwrap()
                else {
                    panic!("expected model invocation")
                };
                assert_eq!(argv.iter().any(|a| a == "--dspark-cumulative"), tuned);
                assert_eq!(argv.iter().any(|a| a == "--dspark-gumbel"), tuned && server);
            }
        }
    }

    #[test]
    fn gb10_tuning_is_scoped_to_default_and_server_sampling() {
        for (suffix, tuned) in [("", true), ("-quality", false)] {
            let path = format!("configs/gb10{suffix}.toml");
            let cfg = printed(&["--config", &path, "--print-config"]);
            assert_eq!(cfg["speculative"]["dspark_gumbel"].as_bool(), Some(tuned));
            for server in [false, true] {
                let args = ["--config", &path, "--model", "test", "--dspark", "draft"];
                let Action::Run(argv) =
                    resolve_for(args.map(OsString::from).into(), server).unwrap()
                else {
                    panic!("expected model invocation")
                };
                for flag in ["--compact-q4", "--io-uring"] {
                    assert_eq!(argv.iter().any(|a| a == flag), tuned);
                }
                assert_eq!(argv.iter().any(|a| a == "--dspark-gumbel"), tuned && server);
                assert!(
                    argv.windows(2)
                        .any(|w| w == ["--decode-experts", if tuned { "5" } else { "6" }])
                );
            }
        }
    }

    #[test]
    fn gb10_fixed_experts_are_scoped_to_iq1_s() {
        let path = "configs/gb10-ud-iq1-s.toml";
        let cfg = printed(&["--config", path, "--print-config"]);
        assert_eq!(
            cfg["paths"]["expert_profile"].as_str(),
            Some("builtin:hayase-1214-iq1-s")
        );
        assert_eq!(cfg["cache"]["warm_expert_cache"].as_bool(), Some(true));
        assert_eq!(cfg["cache"]["resident_experts_only"].as_bool(), Some(true));
        assert_eq!(cfg["io"]["expert_io_stats"].as_bool(), Some(false));
        assert_eq!(cfg["gpu"]["split_q6_attention"].as_bool(), Some(true));
        assert_eq!(cfg["engine"]["ssd_tail_keep"].as_integer(), Some(0));
        assert_eq!(cfg["engine"]["ssd_skip_coverage_pct"].as_integer(), Some(0));
        for key in ["prefill_experts", "decode_experts", "disk_keep"] {
            assert_eq!(cfg["engine"][key].as_integer(), Some(6));
        }
        for (preset, enabled) in [(path, true), ("configs/gb10.toml", false)] {
            let Action::Run(args) = run(&[
                "--config",
                preset,
                "--model",
                "test",
                "--dspark",
                "draft",
                "--expert-io-stats",
            ])
            .unwrap() else {
                panic!()
            };
            assert!(args.iter().any(|a| a == "--expert-io-stats"));
            assert_eq!(args.iter().any(|a| a == "--resident-experts-only"), enabled);
            assert_eq!(args.iter().any(|a| a == "--compact-cold-experts"), enabled);
        }
    }

    #[test]
    fn compact_experts_need_the_fixed_iq1_s_recipe() {
        for preset in ["configs/gb10.toml", "configs/r9700.toml"] {
            assert!(
                run(&[
                    "--config",
                    preset,
                    "--model",
                    "test",
                    "--compact-cold-experts"
                ])
                .is_err()
            );
        }
        assert!(
            run(&[
                "--config",
                "configs/gb10-ud-iq1-s.toml",
                "--model",
                "test",
                "--expert-profile",
                "builtin:strata-ds"
            ])
            .is_err()
        );
    }

    #[test]
    fn prefix_reuse_defaults_to_server_only() {
        for (server, disable, expected) in [
            (false, false, false),
            (true, false, true),
            (true, true, false),
        ] {
            let mut args = vec![
                "--config".into(),
                "configs/gb10.toml".into(),
                "--model".into(),
                "test".into(),
            ];
            if disable {
                args.push("--no-reuse-prefix".into());
            }
            let Action::Run(argv) = resolve_for(args, server).unwrap() else {
                panic!("expected model invocation")
            };
            assert_eq!(argv.iter().any(|a| a == "--reuse-prefix"), expected);
        }
    }

    #[test]
    fn quality_hip_preset_uses_a_copied_host_cache() {
        let Action::Run(args) = run(&[
            "--config",
            "configs/r9700-quality.toml",
            "--model",
            "test.gguf",
        ])
        .unwrap() else {
            panic!("expected model invocation")
        };
        for flag in [
            "--io-uring",
            "--direct-expert-reads",
            "--host-expert-cache-mib",
            "--batch-resident-experts",
        ] {
            assert!(args.iter().any(|a| a == flag));
        }
        assert!(!args.iter().any(|a| a == "--host-expert-file-pages"));
    }

    #[test]
    fn decode_limit_applies_to_ranked_routes_only() {
        let cfg = printed(&["--print-config"]);
        assert_eq!(cfg["engine"]["decode_experts"].as_integer(), Some(6));
        assert_eq!(cfg["gpu"]["compact_q4"].as_bool(), Some(false));
        assert!(run(&["--print-config", "--decode-experts", "4"]).is_err());
        for (n, valid) in [("0", false), ("4", true), ("5", true), ("7", false)] {
            assert_eq!(
                run(&[
                    "--print-config",
                    "--gpu-residual",
                    "--ssd-tail-keep",
                    "1",
                    "--decode-experts",
                    n
                ])
                .is_ok(),
                valid
            );
        }
    }

    #[test]
    fn prefill_limit_is_independent_of_decode() {
        assert_eq!(
            printed(&["--print-config"])["engine"]["prefill_experts"].as_integer(),
            Some(6)
        );
        for (k, valid) in [("0", false), ("1", true), ("3", true), ("7", false)] {
            assert_eq!(
                run(&["--print-config", "--prefill-experts", k]).is_ok(),
                valid
            );
        }
        assert!(
            run(&[
                "--print-config",
                "--prefill-experts",
                "3",
                "--expert-mode",
                "fp32"
            ])
            .is_err()
        );
    }
    #[test]
    fn rank_skip_replaces_implicit_weight_threshold() {
        for (disk, coverage, ok) in [
            ("0", "10", false),
            ("1", "101", false),
            ("1", "10", true),
            ("0", "0", true),
        ] {
            assert_eq!(
                run(&[
                    "--print-config",
                    "--gpu-residual",
                    "--ssd-tail-keep",
                    disk,
                    "--ssd-skip-coverage-pct",
                    coverage
                ])
                .is_ok(),
                ok
            );
        }
        for (ssd, host, ok) in [
            ("0", "2", false),
            ("3", "2", false),
            ("1", "2", true),
            ("1", "6", false),
        ] {
            assert_eq!(
                run(&[
                    "--print-config",
                    "--gpu-residual",
                    "--ssd-tail-keep",
                    ssd,
                    "--host-tail-keep",
                    host
                ])
                .is_ok(),
                ok
            );
        }
        let args = ["--print-config", "--gpu-residual", "--ssd-tail-keep", "3"];
        let cfg = printed(&args);
        assert_eq!(cfg["engine"]["tail_skip_w"].as_float(), Some(0.));
        assert_eq!(cfg["engine"]["ssd_tail_keep"].as_integer(), Some(3));
        assert!(
            run(&[
                "--print-config",
                "--gpu-residual",
                "--ssd-tail-keep",
                "2",
                "--tail-skip-w",
                "0.02"
            ])
            .is_err()
        );
        assert!(run(&["--print-config", "--gpu-residual", "--ssd-tail-keep", "6"]).is_err());
        assert!(
            run(&[
                "--print-config",
                "--no-gpu-residual",
                "--ssd-tail-keep",
                "1"
            ])
            .is_err()
        );
    }
    #[test]
    fn prompt_and_decode_ranks_disable_the_implicit_tail_threshold() {
        let cfg = printed(&["--print-config", "--disk-keep", "3"]);
        assert_eq!(cfg["engine"]["tail_skip_w"].as_float(), Some(0.));
        assert!(
            run(&[
                "--print-config",
                "--disk-keep",
                "3",
                "--tail-skip-w",
                "0.02"
            ])
            .is_err()
        );
        assert!(run(&["--print-config", "--disk-skip-below", "0.15"]).is_err());
        let base = printed(&[
            "--config",
            "configs/gb10.toml",
            "--disk-keep",
            "3",
            "--print-config",
        ]);
        assert_eq!(base["engine"]["disk_keep"].as_integer(), Some(3));
        assert_eq!(base["engine"]["ssd_tail_keep"].as_integer(), Some(1));
        assert_eq!(base["engine"]["tail_skip_w"].as_float(), Some(0.));
        assert_eq!(base["speculative"]["fast_verify"].as_bool(), Some(true));
        assert_eq!(base["engine"]["prefill_experts"].as_integer(), Some(6));
        let prefill = printed(&[
            "--config",
            "configs/gb10.toml",
            "--disk-keep",
            "2",
            "--disk-skip-below",
            "0.20",
            "--print-config",
        ]);
        let mut expected = base;
        expected["engine"]["disk_keep"] = Value::Integer(2);
        expected["engine"]["disk_skip_below"] = Value::Float(0.20);
        assert_eq!(prefill, expected);
    }

    #[test]
    fn combined_disk_policy_defaults_and_precedence() {
        for keep in ["1", "2", "3", "4", "5"] {
            let args = [
                "--print-config",
                "--prefill-experts",
                "3",
                "--disk-keep",
                keep,
            ];
            let cfg = printed(&args);
            assert_eq!(cfg["engine"]["disk_skip_below"].as_float(), Some(1.));
            assert_eq!(cfg["engine"]["tail_skip_w"].as_float(), Some(0.));
            let Action::Print(text) = run(&args).unwrap() else {
                panic!()
            };
            assert!(text.contains("verification: disk_keep"));
            for (flag, value) in [
                ("--max-cold-share", "0.1"),
                ("--vram-cache-mib", "0"),
                ("--expert-mode", "fp32"),
            ] {
                assert!(run(&["--print-config", "--disk-keep", keep, flag, value]).is_err());
            }
        }
        let Action::Print(text) = run(&[
            "--print-config",
            "--config",
            "configs/gb10.toml",
            "--disk-keep",
            "3",
            "--prefill-experts",
            "3",
        ])
        .unwrap() else {
            panic!()
        };
        assert!(text.contains("verification: ssd_tail_keep"));
        assert!(
            run(&[
                "--print-config",
                "--disk-keep",
                "3",
                "--max-cold-share",
                "0"
            ])
            .is_ok()
        );
        let cfg = printed(&[
            "--print-config",
            "--disk-keep",
            "3",
            "--disk-skip-below",
            "0",
        ]);
        assert_eq!(
            cfg["engine"]["tail_skip_w"].as_float(),
            Some(DEFAULT_TAIL_SKIP_W)
        );
    }

    #[test]
    fn disk_tail_defaults_and_overrides() {
        assert_eq!(
            printed(&["--print-config"])["engine"]["tail_skip_w"].as_float(),
            Some(DEFAULT_TAIL_SKIP_W)
        );
        for args in [
            ["--max-cold-share", "0.03"],
            ["--expert-mode", "fp32"],
            ["--tail-skip-w", "0"],
        ] {
            assert_eq!(
                printed(&["--print-config", args[0], args[1]])["engine"]["tail_skip_w"].as_float(),
                Some(0.0)
            );
        }
        assert!(
            run(&[
                "--print-config",
                "--tail-skip-w",
                "0.02",
                "--max-cold-share",
                "0.01"
            ])
            .is_err()
        );
        for bad in ["-0.1", "0.16", "NaN"] {
            assert!(run(&["--print-config", "--tail-skip-w", bad]).is_err());
        }
    }

    #[test]
    fn wide_prefill_is_overridable_and_bounded() {
        let cfg = printed(&[
            "--print-config",
            "--config",
            "configs/r9700.toml",
            "--prefill-chunk",
            "8192",
            "--vram-cache-mib",
            "24640",
        ]);
        assert_eq!(cfg["engine"]["prefill_chunk"].as_integer(), Some(8192));
        assert_eq!(cfg["cache"]["vram_mib"].as_integer(), Some(24640));
        for size in ["0", "129", "8193", "12288", "32768"] {
            assert!(run(&["--print-config", "--prefill-chunk", size]).is_err());
        }
    }

    #[test]
    fn gsq_preset_keeps_standard_placement() {
        let cfg = printed(&["--config", "configs/r9700-gsq.toml", "--print-config"]);
        assert!(cfg["cache"].get("resident_exchange_slots").is_none());
        assert_eq!(cfg["engine"]["host_tail_keep"].as_integer(), Some(5));
        assert_eq!(cfg["engine"]["sparse_prefill"].as_bool(), Some(true));
        assert_eq!(
            cfg["speculative"]["dspark_confidence"].as_float(),
            Some(0.30)
        );
    }

    #[cfg(any(feature = "hip", feature = "cuda"))]
    #[test]
    fn gsq_auto_matches_only_the_hip_first_shard_and_keeps_overrides() {
        let model = "/models/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-00001-of-00005.gguf";
        let preset = if cfg!(feature = "hip") {
            "configs/r9700-gsq.toml"
        } else {
            "configs/gb10.toml"
        };
        let expected = printed(&["--config", preset, "--model", model, "--print-config"]);
        assert_eq!(
            printed(&["--config", "auto", "--model", model, "--print-config"]),
            expected
        );
        assert_eq!(
            printed(&["--model", model, "--config", "auto", "--print-config"]),
            expected
        );
        let custom = printed(&[
            "--dspark-confidence",
            "0.35",
            "--config",
            "auto",
            "--model",
            model,
            "--print-config",
        ]);
        assert_eq!(
            custom["speculative"]["dspark_confidence"].as_float(),
            Some(0.35)
        );
        let other = "/models/GSQ-RCO-IQ1_M/UD-IQ2_XXS.gguf";
        let normal = if cfg!(feature = "hip") {
            "configs/r9700.toml"
        } else {
            "configs/gb10.toml"
        };
        assert_eq!(
            printed(&["--config", "auto", "--model", other, "--print-config"]),
            printed(&["--config", normal, "--model", other, "--print-config"])
        );
    }

    #[cfg(feature = "hip")]
    #[test]
    fn aql_pairs_only_for_ud_iq2_xxs() {
        let first = Path::new(UD_IQ2_XXS_SHARD);
        assert!(use_aql_pairs(first, None));
        assert!(!use_aql_pairs(first, Some("0")));
        assert!(!use_aql_pairs(Path::new(UD_IQ1_S_SHARD), None));
        assert!(!use_aql_pairs(Path::new("other.gguf"), Some("1")));
    }

    #[cfg(feature = "hip")]
    #[test]
    fn ud_index_windows_follow_first_shard_and_explicit_override() {
        for name in [UD_IQ1_S_SHARD, UD_IQ2_XXS_SHARD] {
            let first = Path::new("/models").join(name);
            assert!(use_index_windows(&first, None));
            assert!(!use_index_windows(&first, Some("0")));
            let second = Path::new("/models").join(name.replace("00001", "00002"));
            assert!(!use_index_windows(&second, None));
        }
        let other = Path::new("other.gguf");
        assert!(!use_index_windows(other, None));
        assert!(use_index_windows(other, Some("1")));
        let config = printed(&[
            "--model",
            UD_IQ2_XXS_SHARD,
            "--config",
            "auto",
            "--print-config",
        ]);
        assert_eq!(config["speculative"]["dspark_width"].as_integer(), Some(4));
        assert_eq!(
            config["speculative"]["dspark_confidence"].as_float(),
            Some(0.35)
        );
    }

    #[cfg(feature = "hip")]
    #[test]
    fn ud_iq1_s_auto_uses_resident_preset_only_for_first_shard() {
        let model = "/models/DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00001-of-00005.gguf";
        let cfg = printed(&["--model", model, "--config", "auto", "--print-config"]);
        assert_eq!(
            cfg["cache"]["resident_exchange_slots"].as_integer(),
            Some(32)
        );
        assert_eq!(cfg["engine"]["host_tail_keep"].as_integer(), Some(4));
        assert_eq!(cfg["speculative"]["dspark_width"].as_integer(), Some(5));
        assert_eq!(
            cfg["speculative"]["dspark_confidence"].as_float(),
            Some(0.25)
        );
        assert_eq!(cfg["gpu"]["wide_iq_gate"].as_bool(), Some(true));
        let second = model.replace("00001", "00002");
        let normal = printed(&["--config", "auto", "--model", &second, "--print-config"]);
        assert!(normal["cache"].get("resident_exchange_slots").is_none());
    }

    #[test]
    fn resident_exchange_slots_are_opt_in_and_bounded() {
        let normal = printed(&["--print-config", "--config", "configs/r9700.toml"]);
        assert!(normal["cache"].get("resident_exchange_slots").is_none());
        let cfg = printed(&[
            "--print-config",
            "--config",
            "configs/r9700-gsq-resident.toml",
        ]);
        assert_eq!(
            cfg["cache"]["resident_exchange_slots"].as_integer(),
            Some(32)
        );
        assert_eq!(cfg["engine"]["sparse_prefill"].as_bool(), Some(true));
        assert_eq!(cfg["engine"]["host_tail_keep"].as_integer(), Some(4));
        assert_eq!(
            cfg["speculative"]["dspark_confidence"].as_float(),
            Some(0.30)
        );
        for bad in ["0", "385", "-1"] {
            assert!(run(&["--print-config", "--resident-exchange-slots", bad]).is_err());
        }
    }

    #[test]
    fn presets_inherit_and_cli_wins_even_before_config() {
        let r = printed(&[
            "--print-config",
            "--prefill-chunk",
            "1024",
            "--config",
            "configs/r9700.toml",
            "--no-gpu-router",
        ]);
        assert_eq!(r["engine"]["prefill_chunk"].as_integer(), Some(1024));
        assert_eq!(r["gpu"]["router"].as_bool(), Some(false));
        assert_eq!(r["cache"]["vram_mib"].as_integer(), Some(22592));
        assert_eq!(r["cache"]["vram_headroom_mib"].as_integer(), Some(512));
        let other = printed(&["--config", "configs/r9700-quality.toml", "--print-config"]);
        assert_eq!(other["cache"]["vram_headroom_mib"].as_integer(), Some(1024));
        let g = printed(&["--config", "configs/gb10.toml", "--print-config"]);
        assert_eq!(g["engine"]["prefill_chunk"].as_integer(), Some(4096));
        assert_eq!(g["engine"]["context"], r["engine"]["context"]);
        assert_eq!(g["io"]["weight_read_threads"].as_integer(), Some(12));
        assert!(g["io"]["io_uring"].as_bool().unwrap());
        assert!(r["io"]["io_uring"].as_bool().unwrap());
    }

    #[test]
    fn config_defaults_and_explicit_disables_reach_the_engine() {
        let cfg = printed(&["--print-config"]);
        assert_eq!(cfg["engine"]["context"].as_integer(), Some(262144));
        assert_eq!(cfg["engine"]["max_tokens"].as_integer(), Some(16384));
        let Action::Run(args) =
            run(&["--model", "test", "--context", "512", "--no-gpu-router"]).unwrap()
        else {
            panic!()
        };
        assert_eq!(args[2], "512");
        for flag in [
            "--gpu-residual",
            "--paired-gpu-attention",
            "--tiled-gpu-attention",
            "--weight-copy-stream",
        ] {
            assert!(args.iter().any(|a| a == flag));
        }
        assert!(!args.iter().any(|a| a == "--gpu-router"));
        for flag in ["--no-fp16-kv", "--no-gpu-attention"] {
            let cfg = printed(&["--print-config", flag]);
            assert_eq!(cfg["gpu"]["tiled_attention"].as_bool(), Some(false));
        }
        for flags in [
            &["--expert-mode", "fp32"][..],
            &["--vram-cache-mib", "0"],
            &["--no-gpu-attention"],
        ] {
            let cfg = printed(&[&["--print-config"][..], flags].concat());
            assert_eq!(cfg["gpu"]["residual"].as_bool(), Some(false));
        }
    }

    #[test]
    fn preset_routing_and_geometry() {
        for (machine, normal, quality) in [("r9700", 16384, 8192), ("gb10", 4096, 512)] {
            for (suffix, chunk) in [("", normal), ("-quality", quality)] {
                let path = format!("configs/{machine}{suffix}.toml");
                let cfg = printed(&["--config", &path, "--print-config"]);
                let engine = &cfg["engine"];
                assert_eq!(engine["prefill_chunk"].as_integer(), Some(chunk));
                assert_eq!(engine["skip_interior"].as_bool(), Some(suffix.is_empty()));
                assert_eq!(engine["tail_skip_w"].as_float(), Some(0.0));
                assert_eq!(engine["prefill_experts"].as_integer(), Some(6));
                assert_eq!(engine["disk_keep"].as_integer(), Some(6));
                let ranks = match (machine, suffix) {
                    ("r9700", "") => (2, 5, 75),
                    ("gb10", "") => (1, 0, 15),
                    _ => (0, 0, 0),
                };
                assert_eq!(
                    (
                        engine["ssd_tail_keep"].as_integer().unwrap(),
                        engine["host_tail_keep"].as_integer().unwrap(),
                        engine["ssd_skip_coverage_pct"].as_integer().unwrap()
                    ),
                    ranks
                );
                assert_eq!(
                    cfg["speculative"]["fast_verify"].as_bool(),
                    Some(suffix != "-quality")
                );
                if suffix == "-quality" {
                    assert!(
                        !cfg["speculative"]
                            .as_table()
                            .unwrap()
                            .contains_key("dspark_width")
                    );
                    assert_eq!(engine["prompt_skip"].as_bool(), Some(false));
                }
            }
        }
    }

    #[cfg(any(feature = "cuda", feature = "hip"))]
    #[test]
    fn auto_selects_compiled_backend() {
        let auto = printed(&["--config", "auto", "--print-config"]);
        let preset = if cfg!(feature = "cuda") {
            "configs/gb10.toml"
        } else {
            "configs/r9700.toml"
        };
        assert_eq!(auto, printed(&["--config", preset, "--print-config"]));
    }

    #[test]
    fn r9700_builtin_ranking_allows_local_overrides() {
        let preset = "configs/r9700.toml";
        let cfg = printed(&["--config", preset, "--print-config"]);
        assert_eq!(
            cfg["paths"]["expert_profile"].as_str(),
            Some("builtin:hayase-1214")
        );
        let legacy = printed(&[
            "--config",
            preset,
            "--expert-profile",
            "builtin:strata-ds",
            "--print-config",
        ]);
        assert_eq!(
            legacy["paths"]["expert_profile"].as_str(),
            Some("builtin:strata-ds")
        );
        let local = printed(&[
            "--config",
            preset,
            "--expert-profile",
            "local.json",
            "--print-config",
        ]);
        assert_eq!(
            local["paths"]["expert_profile"].as_str(),
            Some("local.json")
        );
        for preset in ["configs/r9700-quality.toml", "configs/gb10.toml"] {
            let cfg = printed(&["--config", preset, "--print-config"]);
            assert!(
                cfg.get("paths")
                    .and_then(|v| v.get("expert_profile"))
                    .is_none()
            );
        }
    }

    #[test]
    fn legacy_arguments_override_paths_without_repeating_flags() {
        let Action::Run(v) = run(&[
            "--config",
            "configs/r9700.toml",
            "--model",
            "old",
            "--ds41-text",
            "model a",
            "8",
            "--expert-profile",
            "p",
            "--no-weight-copy-stream",
            "--no-q8-attention-output",
            "tokenizer",
            "--config",
        ])
        .unwrap() else {
            panic!()
        };
        assert_eq!(&v[..3], ["--ds41-text", "model a", "8"]);
        assert_eq!(&v[v.len() - 2..], ["tokenizer", "--config"]);
        assert!(!v.iter().any(|x| x == "old" || x == "--weight-copy-stream"));
        assert!(v.iter().any(|x| x == "--no-q8-attention-output"));
        assert_eq!(v.iter().filter(|x| *x == "--expert-profile").count(), 1);
    }

    #[test]
    fn reject_typos_invalid_values_and_cycles() {
        let file =
            std::env::temp_dir().join(format!("hayase-settings-{}.toml", std::process::id()));
        let name = file.to_str().unwrap();
        let cycle = format!("extends = {:?}", file.file_name().unwrap());
        fs::File::create_new(&file).unwrap();
        for doc in [
            "[unknown]",
            "[engine]\nbos_policy='auto'",
            "[engine]\nbos_policy=true",
            "[gpu]\nrotuer=true",
            "[io]\nio_uring=1",
            "[engine]\nprefill_chunk=130",
            "[engine]\ndisk_keep=0",
            "[engine]\ndisk_keep=7",
            "[engine]\ndisk_skip_below=1.01",
            &cycle,
        ] {
            fs::write(&file, doc).unwrap();
            assert!(run(&["--print-config", "--config", name]).is_err());
        }
        fs::remove_file(file).unwrap();
        assert!(run(&["--print-config", "--no-context"]).is_err());
        assert!(run(&["--print-config", "--weight-read-threads", "33"]).is_err());
        assert!(run(&["--config", "configs/gb10.toml"]).is_err());
    }

    #[test]
    fn config_round_trip_keeps_explicit_switches_and_omits_prompt() {
        let Action::Print(text) = run(&[
            "--config",
            "configs/gb10.toml",
            "--print-config",
            "--ds41-text",
            "synthetic",
            "42",
            "--io-uring",
            "tokenizer",
            "PRIVATE_SENTINEL",
        ])
        .unwrap() else {
            panic!()
        };
        assert!(!text.contains("PRIVATE_SENTINEL"));
        let file =
            std::env::temp_dir().join(format!("hayase-round-trip-{}.toml", std::process::id()));
        fs::File::create_new(&file).unwrap();
        fs::write(&file, &text).unwrap();
        let parsed = printed(&["--print-config", "--config", file.to_str().unwrap()]);
        fs::remove_file(file).unwrap();
        assert_eq!(parsed, toml::from_str::<Table>(&text).unwrap());
    }
}
