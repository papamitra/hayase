//! Resolve DS4.1 presets before loading the tokenizer, model or GPU.
//! Feed the canonical options through the same runtime checks as legacy invocations.
use std::{collections::BTreeMap, ffi::OsString, fs, path::Path};
use toml::{Table, Value};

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
    #[cfg(feature = "teacher-bench")]
    ("paths.teacher_dir", "teacher-dir", Text),
    ("paths.stream_json", "stream-json", Text),
    ("paths.uncensor", "uncensor", Text),
    ("paths.expert_profile", "expert-profile", Text),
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
    ("engine.ssd_tail_keep", "ssd-tail-keep", Number(0, 5)),
    ("engine.host_tail_keep", "host-tail-keep", Number(0, 5)),
    (
        "engine.ssd_skip_coverage_pct",
        "ssd-skip-coverage-pct",
        Number(0, 100),
    ),
    ("engine.tail_skip_w", "tail-skip-w", Fraction(0.15)),
    ("engine.max_cold_share", "max-cold-share", Fraction(0.15)),
    ("engine.disk_keep", "disk-keep", Number(1, 6)),
    ("engine.disk_skip_below", "disk-skip-below", Fraction(1.0)),
    ("engine.legacy_expert_q8", "legacy-expert-q8", OFF),
    ("cache.vram_mib", "vram-cache-mib", MIB),
    ("cache.vram_headroom_mib", "vram-headroom-mib", MIB),
    ("cache.adaptive_iq_mib", "adaptive-iq-mib", MIB),
    ("cache.host_expert_mib", "host-expert-cache-mib", MIB),
    (
        "cache.host_expert_file_pages",
        "host-expert-file-pages",
        OFF,
    ),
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
    ("gpu.q8_engram", "q8-engram", ON),
    ("gpu.paired_attention_input", "paired-attention-input", ON),
    ("gpu.fused_attention_input", "fused-attention-input", ON),
    ("gpu.chain_attention_input", "chain-attention-input", OFF),
    ("gpu.attention", "gpu-attention", Toggle),
    ("gpu.fp16_kv", "fp16-kv", Toggle),
    ("gpu.paired_attention", "paired-gpu-attention", OFF),
    ("gpu.tensor_core_prefill", "tensor-core-prefill", OFF),
    ("gpu.tiled_attention", "tiled-gpu-attention", OFF),
    ("gpu.residual", "gpu-residual", OFF),
    ("gpu.residual_prefill", "gpu-residual-prefill", OFF),
    ("speculative.adaptive_ngram", "adaptive-ngram", OFF),
    (
        "speculative.dspark_resident_only",
        "dspark-resident-only",
        OFF,
    ),
    ("speculative.auto_verify", "auto-verify", OFF),
    ("speculative.fast_verify", "fast-verify", OFF),
    ("speculative.cost_draft", "cost-draft", OFF),
    ("cache.route_history", "route-history", OFF),
    ("io.layer_lookahead", "layer-lookahead", OFF),
    ("gpu.iq_reuse", "iq-reuse", OFF),
    ("gpu.wide_iq_gate", "wide-iq-gate", OFF),
    ("engine.cluster_index", "cluster-index", OFF),
    ("engine.prompt_skip", "prompt-skip", OFF),
    ("engine.skip_interior", "skip-interior", OFF),
    ("engine.rebuild_upper_cache", "rebuild-upper-cache", OFF),
    ("gpu.wmma_experts", "wmma-experts", OFF),
    ("gpu.wmma_dense", "wmma-dense", OFF),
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
    // Prefer real files, including user copies of the former per-preset files.
    let mut selected = None;
    let text = match fs::read_to_string(path) {
        Ok(text) => text,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
            let (file, preset) = if let Some((file, preset)) = name.split_once(".toml#") {
                (format!("{file}.toml"), preset)
            } else if let Some((machine @ ("gb10" | "r9700"), preset)) =
                name.strip_suffix(".toml").and_then(|s| s.split_once('-'))
            {
                (format!("{machine}.toml"), preset)
            } else {
                return Err(format!("{}: {e}", path.display()));
            };
            selected = Some(preset);
            let file = path.with_file_name(file);
            fs::read_to_string(&file).map_err(|e| format!("{}: {e}", file.display()))?
        }
        Err(e) => return Err(format!("{}: {e}", path.display())),
    };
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
    let presets = doc.remove("presets");
    let default = doc.remove("default_preset");
    apply_sections(doc, values)?;
    if presets.is_none() && default.is_none() && selected.is_none() {
        return Ok(());
    }
    let Some(Value::Table(mut presets)) = presets else {
        return Err("expected [presets]".into());
    };
    let Some(Value::String(default)) = default else {
        return Err("expected a default_preset name".into());
    };
    let mut name = selected.unwrap_or(&default).to_owned();
    let mut layers = Vec::new();
    loop {
        let Some(Value::Table(mut layer)) = presets.remove(&name) else {
            return Err(format!(
                "{}: unknown, invalid or cyclic preset {name}",
                path.display()
            ));
        };
        let parent = layer.remove("extends");
        layers.push(layer);
        match parent {
            None => break,
            Some(Value::String(parent)) => name = parent,
            _ => return Err("preset extends must be a preset name".into()),
        }
    }
    for layer in layers.into_iter().rev() {
        apply_sections(layer, values)?;
    }
    Ok(())
}

fn apply_sections(doc: Table, values: &mut Settings) -> Result<()> {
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
            "--config" => {
                let name = next(&mut args, flag)?;
                let path = if name == "auto" {
                    Path::new("configs").join(machine_file()?)
                } else {
                    name.into()
                };
                load(&path, 0, &mut values)?;
            }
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
    values.extend(overrides);
    if server {
        values
            .entry("engine.reuse_prefix")
            .or_insert(Value::Boolean(true));
    }
    let disk = defaults(&mut values)?;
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

fn fraction(value: &Value) -> f64 {
    value
        .as_float()
        .unwrap_or_else(|| value.as_integer().unwrap() as f64)
}

fn defaults(values: &mut Settings) -> Result<bool> {
    values
        .entry("engine.bos_policy")
        .or_insert_with(|| Value::String("model".into()));
    for &(key, _, kind) in OPTIONS {
        if let Switch(default) = kind {
            values.entry(key).or_insert(Value::Boolean(default));
        }
    }
    for (key, n) in [
        ("engine.context", 128),
        ("engine.prefill_experts", 6),
        ("engine.disk_keep", 6),
        ("engine.ssd_skip_coverage_pct", 0),
        ("engine.ssd_tail_keep", 0),
        ("engine.host_tail_keep", 0),
        ("engine.prefill_chunk", 1),
        (
            "speculative.ngram_draft",
            if values["speculative.adaptive_ngram"].as_bool() == Some(true) {
                5
            } else {
                0
            },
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
    if disk == 0 && values["engine.ssd_skip_coverage_pct"].as_integer().unwrap() > 0 {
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
    fn named_presets_match_defaults_and_legacy_names() {
        for (machine, default, names) in [
            (
                "r9700",
                "long",
                "base direct classic balanced long fast low-io prefill",
            ),
            ("gb10", "base", "base quality long fast prefill"),
        ] {
            let file = format!("configs/{machine}.toml");
            let config = |name: &str| printed(&["--config", name, "--print-config"]);
            assert_eq!(config(&file), config(&format!("{file}#{default}")));
            for name in names.split_whitespace() {
                assert_eq!(
                    config(&format!("{file}#{name}")),
                    config(&format!("configs/{machine}-{name}.toml"))
                );
            }
            assert!(run(&["--config", &format!("{file}#missing"), "--print-config"]).is_err());
        }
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
    fn balanced_and_long_enable_route_history() {
        for file in [
            "configs/r9700.toml",
            "configs/r9700-long.toml",
            "configs/r9700-balanced.toml",
            "configs/gb10.toml",
            "configs/gb10-fast.toml",
        ] {
            let base = printed(&["--config", file, "--print-config"]);
            assert_eq!(
                base["cache"]["route_history"].as_bool(),
                Some(file.starts_with("configs/r9700"))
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
    fn direct_hip_preset_uses_a_copied_host_cache() {
        let Action::Run(args) = run(&[
            "--config",
            "configs/r9700-direct.toml",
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
        assert!(run(&["--print-config", "--ssd-tail-keep", "1"]).is_err());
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
        let fast = printed(&["--config", "configs/gb10-fast.toml", "--print-config"]);
        assert_eq!(fast["engine"]["disk_keep"].as_integer(), Some(3));
        assert_eq!(fast["engine"]["ssd_tail_keep"].as_integer(), Some(1));
        assert_eq!(fast["engine"]["tail_skip_w"].as_float(), Some(0.));
        assert_eq!(fast["speculative"]["fast_verify"].as_bool(), Some(true));
        assert_eq!(fast["engine"]["prefill_experts"].as_integer(), Some(6));
        let prefill = printed(&["--config", "configs/gb10-prefill.toml", "--print-config"]);
        let mut expected = fast;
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
            "configs/gb10-fast.toml",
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
        assert_eq!(r["cache"]["vram_mib"].as_integer(), Some(22080));
        let g = printed(&["--config", "configs/gb10.toml", "--print-config"]);
        assert_eq!(g["engine"]["prefill_chunk"].as_integer(), Some(512));
        assert_eq!(g["engine"]["context"], r["engine"]["context"]);
        assert_eq!(g["io"]["weight_read_threads"].as_integer(), Some(12));
        assert!(!g["io"]["io_uring"].as_bool().unwrap());
        assert!(r["io"]["io_uring"].as_bool().unwrap());
    }

    #[test]
    fn long_text_keeps_balanced_geometry_and_full_prefill_routes() {
        let mut expected = printed(&["--config", "configs/r9700-balanced.toml", "--print-config"]);
        expected["engine"]["skip_interior"] = Value::Boolean(true);
        expected["engine"]["ssd_tail_keep"] = Value::Integer(2);
        expected["engine"]["ssd_skip_coverage_pct"] = Value::Integer(60);
        let long = printed(&["--config", "configs/r9700-long.toml", "--print-config"]);
        assert_eq!(long, expected);
        assert_eq!(
            long,
            printed(&["--config", "configs/r9700.toml", "--print-config"])
        );
        assert_eq!(long["engine"]["prefill_experts"].as_integer(), Some(6));
        assert_eq!(long["engine"]["disk_keep"].as_integer(), Some(6));
    }

    #[test]
    fn r9700_preserves_balanced_and_other_presets() {
        let mut base = printed(&["--config", "configs/r9700-classic.toml", "--print-config"]);
        assert_eq!(base["engine"]["prefill_chunk"].as_integer(), Some(8192));
        assert_eq!(base["cache"]["vram_mib"].as_integer(), Some(24640));
        let mut balanced = base.clone();
        balanced["engine"]["prefill_chunk"] = Value::Integer(16384);
        balanced["cache"]["vram_mib"] = Value::Integer(22080);
        balanced["engine"]["host_tail_keep"] = Value::Integer(4);
        balanced["gpu"]["wmma_dense"] = Value::Boolean(true);
        balanced["gpu"]["wmma_experts"] = Value::Boolean(true);
        assert_eq!(base["cache"]["route_history"].as_bool(), Some(false));
        let previous = balanced.clone();
        balanced["cache"]["route_history"] = Value::Boolean(true);
        let path = "configs/r9700-balanced.toml";
        assert_eq!(
            previous,
            printed(&["--config", path, "--no-route-history", "--print-config"])
        );
        assert_eq!(balanced, printed(&["--config", path, "--print-config"]));
        let fast = printed(&["--config", "configs/r9700-fast.toml", "--print-config"]);
        assert_eq!(base["engine"]["prefill_experts"].as_integer(), Some(6));
        assert_eq!(base["gpu"]["wmma_dense"].as_bool(), Some(false));
        assert_eq!(base["gpu"]["wmma_experts"].as_bool(), Some(false));
        assert_eq!(base["engine"]["ssd_tail_keep"].as_integer(), Some(1));
        assert_eq!(base["engine"]["host_tail_keep"].as_integer(), Some(2));
        assert_eq!(
            base["engine"]["ssd_skip_coverage_pct"].as_integer(),
            Some(0)
        );
        assert_eq!(base["speculative"]["fast_verify"].as_bool(), Some(true));
        let mut low_io = base.clone();
        low_io["engine"]["ssd_skip_coverage_pct"] = Value::Integer(15);
        assert_eq!(
            low_io,
            printed(&["--config", "configs/r9700-low-io.toml", "--print-config"])
        );
        base["engine"]["prefill_experts"] = Value::Integer(4);
        base["gpu"]["wmma_dense"] = Value::Boolean(true);
        base["gpu"]["wmma_experts"] = Value::Boolean(true);
        assert_eq!(base, fast);
        let prefill = printed(&["--config", "configs/r9700-prefill.toml", "--print-config"]);
        assert_eq!(prefill["engine"]["prefill_experts"].as_integer(), Some(3));
        assert_eq!(prefill["engine"]["ssd_tail_keep"].as_integer(), Some(0));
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
            "default_preset='a'\n[presets.a]\nextends='b'\n[presets.b]\nextends='a'",
            "default_preset='a'\n[presets.a.engine]\nunknown=true",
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
