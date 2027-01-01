use std::{
    ffi::OsString,
    io::{self, BufRead, Write},
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    time::{Instant, SystemTime, UNIX_EPOCH},
};

mod draft_cost;
#[cfg(feature = "teacher-bench")]
mod teacher;
mod trigram;
use super::dspark;
use super::{
    CONTEXT, DeepSeek41, EXPERTS, ExpertMode, LAYERS, MAX_CONTEXT, MAX_WEIGHT_READ_THREADS,
    routing_profile,
};
use crate::gguf::{Gguf, Value};
use crate::models::config::BosPolicy;
use crate::models::session::{Event, Request as StreamRequest, Session};
use crate::packed_gpu::WeightCacheBudget;
use serde_json::{Value as Json, json};
use tokenizers::Tokenizer;

const DEFAULT_DSPARK_BACKOFF: usize = 4;

pub(in crate::models) fn import_counts(
    args: &mut impl Iterator<Item = OsString>,
) -> io::Result<()> {
    let (Some(model), Some(counts), Some(output), None) =
        (args.next(), args.next(), args.next(), args.next())
    else {
        return Err(super::invalid(
            "usage: hayase --ds41-import-counts MODEL.gguf COUNTS.txt OUTPUT.json",
        ));
    };
    let model = Gguf::open(Path::new(&model))?;
    routing_profile::import(&model, Path::new(&counts), Path::new(&output))
}

// Avoid copying arbitrary metadata into timing logs.
fn trace_model(version: Option<&str>) -> &'static str {
    match version {
        Some("1017") => "deepseek-v4.1-flash-1017",
        Some("1214") => "deepseek-v4.1-flash-1214",
        _ => "deepseek-v4.1-flash",
    }
}

#[test]
fn timing_labels_are_specific_only_for_known_versions() {
    assert_eq!(trace_model(Some("1017")), "deepseek-v4.1-flash-1017");
    assert_eq!(trace_model(Some("1214")), "deepseek-v4.1-flash-1214");
    assert_eq!(trace_model(None), "deepseek-v4.1-flash");
    assert_eq!(trace_model(Some("other")), "deepseek-v4.1-flash");
}

/// Indexed by the number of candidates actually sent to the target.
/// Width zero includes empty proposals, but not backoff or n-gram rounds.
#[derive(Default, Clone, Copy, serde::Serialize)]
struct DraftTiming {
    rounds: usize,
    accepted: usize,
    draft_ns: u64,
    target_ns: u64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::models) enum InputMode {
    TokenIds,
    Text,
    Batch,
}

impl InputMode {
    fn name(self) -> &'static str {
        match self {
            Self::TokenIds => "token_ids",
            Self::Text => "text",
            Self::Batch => "token_batch",
        }
    }
}

struct Trace {
    request: Option<usize>,
    started: Instant,
    read_bytes: Option<u64>,
    content: bool,
    detail: bool,
}

impl Trace {
    fn emit(&self, event: &str, data: Json) -> io::Result<()> {
        let mut entry = json!({
            "schema": 1,
            "event": event,
            "pid": std::process::id(),
            "elapsed_ns": self.started.elapsed().as_nanos() as u64,
            "unix_ns": SystemTime::now().duration_since(UNIX_EPOCH).ok()
                .map(|time| time.as_nanos() as u64),
            "data": data,
        });
        if let Some(request) = self.request {
            entry["request"] = json!(request);
        }
        let mut output = io::stderr().lock();
        writeln!(output, "{entry}")
    }

    fn step(
        &mut self,
        engine: &mut DeepSeek41<'_>,
        started: Instant,
        (position, tokens): (usize, usize),
        phase: &str,
        logits: bool,
    ) -> io::Result<u64> {
        let wall_ns = started.elapsed().as_nanos() as u64;
        if !self.detail {
            return Ok(wall_ns);
        }
        let read_bytes = process_read_bytes();
        let storage_read_bytes = read_bytes
            .zip(self.read_bytes)
            .and_then(|(after, before)| after.checked_sub(before));
        self.read_bytes = read_bytes;
        self.emit(
            "step",
            json!({
                "position": position,
                "tokens": tokens,
                "phase": phase,
                "logits": logits,
                "wall_ns": wall_ns,
                "process_storage_read_bytes": storage_read_bytes,
                "host_memory": process_memory(),
                "profile": engine.take_profile(),
            }),
        )?;
        Ok(wall_ns)
    }
}

fn process_read_bytes() -> Option<u64> {
    let stat = std::fs::read_to_string("/proc/self/io").ok()?;
    stat.lines()
        .find_map(|line| line.strip_prefix("read_bytes: "))?
        .parse()
        .ok()
}

fn process_memory() -> Json {
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let metric = |name| {
        status
            .lines()
            .find_map(|line| line.strip_prefix(name))
            .and_then(|line| line.split_whitespace().next())
            .and_then(|value| value.parse::<u64>().ok())
            .map(|kib| kib * 1024)
    };
    json!({
        "rss_bytes": metric("VmRSS:"),
        "peak_rss_bytes": metric("VmHWM:"),
    })
}

pub(in crate::models) fn run(
    args: impl Iterator<Item = OsString>,
    mode: InputMode,
    output: impl Write,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    run_session(args, mode, output, None)
}

pub(in crate::models) fn run_session(
    args: impl Iterator<Item = OsString>,
    mode: InputMode,
    mut output: impl Write,
    mut session: Option<&mut dyn Session>,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let serving = session.is_some();
    let mut args = args.peekable();
    let path = args.next().ok_or("pass the first DS GGUF shard")?;
    let limit = args.next().ok_or("pass the number of output tokens")?;
    let limit: usize = limit
        .to_str()
        .ok_or("invalid output token limit")?
        .parse()?;
    if !(1..=MAX_CONTEXT).contains(&limit) {
        return Err(format!("output token limit must be 1..={MAX_CONTEXT}").into());
    }
    let mut context = CONTEXT;
    let mut vector = None;
    let mut stream_tokenizer = None;
    let mut reuse_prefix = false;
    let mut profile = false;
    let mut timing = false;
    #[cfg(feature = "teacher-bench")]
    let mut teacher_dir = None;
    let mut trace_content = false;
    let mut cache_limit = None;
    let mut vram_headroom = None;
    let mut adaptive_iq = 0;
    let mut host_cache_limit = 0;
    let mut resident_exchange_slots = None;
    let mut host_headroom = None;
    let mut host_expert_file_pages = false;
    let mut cold_map = None;
    let mut cold_count = None;
    let mut skip_from = None;
    let mut placements = None;
    let mut stats_output = None;
    let mut counts_output = None;
    let mut weight_copy_stream = false;
    let mut gpu_router = false;
    let mut wave32_matvec = None;
    let mut expert_read_ahead = false;
    let mut io_uring = false;
    let mut prefetch_engram = false;
    let mut populate_host_pages = false;
    let mut expert_mirror = None;
    let mut direct_expert_reads = false;
    let mut warm_expert_cache = false;
    let mut resident_experts_only = false;
    let mut compact_cold_experts = false;
    let mut expert_io_stats = false;
    let mut weight_read_threads = None;
    let mut parallel_attention = false;
    let mut grouped_attention_heads = true;
    let mut resident_experts_first = false;
    let mut batch_resident_experts = false;
    let mut fused_expert_gate_up = None;
    let mut grouped_attention_output = true;
    let mut q8_attention_output = None;
    let mut q8_attention_input = None;
    let mut bf16_residual_mix = true;
    let mut q8_output_head = true;
    let mut q8_engram = true;
    let mut paired_attention_input = true;
    let mut fused_attention_input = true;
    let mut chained_attention_input = false;
    let mut gpu_attention = None;
    let mut fp16_kv = None;
    let mut paired_gpu_attention = false;
    let mut tiled_attention = false;
    let mut gpu_residual = false;
    let mut gpu_residual_prefill = false;
    let mut tensor_prefill = false;
    let mut k_tensor_prefill = false;
    let mut prefill_chunk = 1;
    let mut adaptive_ngram = false;
    let mut trigram_draft = false;
    let mut compact_q4 = false;
    let mut split_q6 = false;
    let mut dspark_gumbel = false;
    let mut dspark_resident_only = false;
    let mut auto_verify = false;
    let mut fast_verify = false;
    let mut cost_draft = false;
    let mut route_history = false;
    let mut layer_lookahead = false;
    let mut iq_reuse = false;
    let mut wide_iq_gate = false;
    let mut cluster_index = false;
    let mut adaptive_verification = false;
    let mut skip_lone_ssd = false;
    let mut sparse_prefill = false;
    let mut prompt_skip = false;
    let mut skip_interior = false;
    let mut rebuild_upper_cache = false;
    let mut wmma_experts = false;
    let mut wmma_dense = false;
    let mut wmma_scores = false;
    let mut wmma_index = false;
    let mut wmma_attention = false;
    let mut fp16_index = false;
    let mut cpu_expert = false;
    let mut auto_expert_gemm = false;
    let mut ngram_draft = None;
    let mut ple_path = None;
    let mut draft_path = None;
    let mut draft_cache = None;
    let mut draft_host_cache = None;
    let mut draft_confidence = None;
    let mut cumulative = false;
    let mut max_draft_width = None;
    let mut max_draft_backoff = None;
    let mut expert_mode = None;
    let mut bos_policy = BosPolicy::default();
    let mut max_cold_share = None;
    let mut decode_experts = super::TOP_EXPERTS;
    let mut prefill_experts = super::TOP_EXPERTS;
    let mut ssd_tail_keep = 0usize;
    let mut host_tail_keep = 0usize;
    let mut ssd_skip_coverage_pct = 0u32;
    let mut tail_skip_w = None;
    let mut disk_keep = super::TOP_EXPERTS;
    let mut disk_skip_below = None;
    let mut legacy_expert_q8 = false;
    while let Some(arg) = args.next_if(|arg| {
        arg == "--trace"
            || arg == "--trace-content"
            || arg == "--stream-json"
            || arg == "--reuse-prefix"
            || arg == "--timing"
            || (cfg!(feature = "teacher-bench") && arg == "--teacher-dir")
            || arg == "--uncensor"
            || arg == "--vram-cache-mib"
            || arg == "--vram-headroom-mib"
            || arg == "--adaptive-iq-mib"
            || arg == "--host-headroom-mib"
            || arg == "--resident-exchange-slots"
            || arg == "--host-expert-cache-mib"
            || arg == "--host-expert-file-pages"
            || arg == "--dspark-cold-map"
            || arg == "--expert-profile"
            || arg == "--expert-stats-out"
            || arg == "--expert-profile-out"
            || arg == "--weight-copy-stream"
            || arg == "--gpu-router"
            || arg == "--wave32-matvec"
            || arg == "--no-wave32-matvec"
            || arg == "--prefetch-engram"
            || arg == "--populate-host-pages"
            || arg == "--io-uring"
            || arg == "--expert-mirror"
            || arg == "--expert-read-ahead"
            || arg == "--direct-expert-reads"
            || arg == "--resident-experts-only"
            || arg == "--compact-cold-experts"
            || arg == "--expert-io-stats"
            || arg == "--warm-expert-cache"
            || arg == "--parallel-weight-reads"
            || arg == "--weight-read-threads"
            || arg == "--parallel-attention"
            || arg == "--no-group-attention-heads"
            || arg == "--resident-experts-first"
            || arg == "--batch-resident-experts"
            || arg == "--fuse-expert-gate-up"
            || arg == "--no-fuse-expert-gate-up"
            || arg == "--no-grouped-attention-output"
            || arg == "--q8-attention-output"
            || arg == "--no-q8-attention-output"
            || arg == "--q8-attention-input"
            || arg == "--no-q8-attention-input"
            || arg == "--no-bf16-residual-mix"
            || arg == "--no-q8-output-head"
            || arg == "--no-q8-engram"
            || arg == "--no-paired-attention-input"
            || arg == "--no-fused-attention-input"
            || arg == "--chain-attention-input"
            || arg == "--gpu-attention"
            || arg == "--no-gpu-attention"
            || arg == "--fp16-kv"
            || arg == "--no-fp16-kv"
            || arg == "--paired-gpu-attention"
            || arg == "--tensor-core-prefill"
            || arg == "--k-tensor-prefill"
            || arg == "--tiled-gpu-attention"
            || arg == "--gpu-residual"
            || arg == "--gpu-residual-prefill"
            || arg == "--context"
            || arg == "--prefill-chunk"
            || arg == "--trigram-draft"
            || arg == "--adaptive-ngram"
            || arg == "--compact-q4"
            || arg == "--split-q6-attention"
            || arg == "--dspark-gumbel"
            || arg == "--dspark-skip-lone-ssd"
            || arg == "--dspark-resident-only"
            || arg == "--auto-verify"
            || arg == "--fast-verify"
            || arg == "--cost-draft"
            || arg == "--route-history"
            || arg == "--layer-lookahead"
            || arg == "--iq-reuse"
            || arg == "--wide-iq-gate"
            || arg == "--cluster-index"
            || arg == "--adaptive-verification"
            || arg == "--sparse-prefill"
            || arg == "--prompt-skip"
            || arg == "--skip-interior"
            || arg == "--rebuild-upper-cache"
            || arg == "--wmma-experts"
            || arg == "--wmma-dense"
            || arg == "--wmma-scores"
            || arg == "--wmma-index"
            || arg == "--wmma-attention"
            || arg == "--fp16-index"
            || arg == "--cpu-expert"
            || arg == "--auto-expert-gemm"
            || arg == "--ngram-draft"
            || arg == "--ple"
            || arg == "--dspark"
            || arg == "--dspark-cache-mib"
            || arg == "--dspark-host-cache-mib"
            || arg == "--dspark-cumulative"
            || arg == "--dspark-confidence"
            || arg == "--dspark-cold-count"
            || arg == "--dspark-skip-from"
            || arg == "--dspark-width"
            || arg == "--dspark-backoff"
            || arg == "--ssd-tail-keep"
            || arg == "--host-tail-keep"
            || arg == "--decode-experts"
            || arg == "--prefill-experts"
            || arg == "--ssd-skip-coverage-pct"
            || arg == "--expert-mode"
            || arg == "--bos-policy"
            || arg == "--tail-skip-w"
            || arg == "--max-cold-share"
            || arg == "--disk-keep"
            || arg == "--disk-skip-below"
            || arg == "--q8-experts"
            || arg == "--legacy-expert-q8"
    }) {
        #[cfg(feature = "teacher-bench")]
        if arg == "--teacher-dir" {
            teacher_dir = Some(args.next().ok_or("--teacher-dir requires a directory")?);
            timing = true;
            continue;
        }
        if arg == "--trace" || arg == "--trace-content" {
            profile = true;
            trace_content |= arg == "--trace-content";
        } else if arg == "--reuse-prefix" {
            reuse_prefix = true;
        } else if arg == "--stream-json" {
            if mode != InputMode::Batch {
                return Err("--stream-json requires --ds41-batch".into());
            }
            stream_tokenizer = Some(Tokenizer::from_file(
                args.next().ok_or("--stream-json requires tokenizer.json")?,
            )?);
        } else if arg == "--timing" {
            timing = true;
        } else if arg == "--weight-copy-stream" {
            weight_copy_stream = true;
        } else if arg == "--gpu-router" {
            gpu_router = true;
        } else if arg == "--direct-expert-reads" {
            direct_expert_reads = true;
        } else if arg == "--resident-experts-only" {
            resident_experts_only = true;
        } else if arg == "--compact-cold-experts" {
            compact_cold_experts = true;
        } else if arg == "--expert-io-stats" {
            expert_io_stats = true;
        } else if arg == "--warm-expert-cache" {
            warm_expert_cache = true;
        } else if arg == "--prefetch-engram" {
            prefetch_engram = true;
        } else if arg == "--populate-host-pages" {
            populate_host_pages = true;
        } else if arg == "--io-uring" {
            io_uring = true;
        } else if arg == "--expert-stats-out" {
            if stats_output.is_some() {
                return Err("pass --expert-stats-out only once".into());
            }
            stats_output = Some(args.next().ok_or("--expert-stats-out requires a path")?);
        } else if arg == "--expert-mirror" {
            expert_mirror = Some(std::path::PathBuf::from(
                args.next().ok_or("--expert-mirror requires a directory")?,
            ));
        } else if arg == "--expert-read-ahead" {
            expert_read_ahead = true;
        } else if arg == "--host-expert-file-pages" {
            host_expert_file_pages = true;
        } else if arg == "--parallel-weight-reads" {
            weight_read_threads.get_or_insert(3);
        } else if arg == "--weight-read-threads" {
            weight_read_threads = Some(
                args.next()
                    .and_then(|arg| arg.to_str()?.parse().ok())
                    .filter(|threads| (1..=MAX_WEIGHT_READ_THREADS).contains(threads))
                    .ok_or("--weight-read-threads requires an integer from 1 to 32")?,
            );
        } else if arg == "--parallel-attention" {
            parallel_attention = true;
        } else if arg == "--no-group-attention-heads" {
            grouped_attention_heads = false;
        } else if arg == "--resident-experts-first" {
            resident_experts_first = true;
        } else if arg == "--batch-resident-experts" {
            batch_resident_experts = true;
        } else if arg == "--no-grouped-attention-output" {
            grouped_attention_output = false;
        } else if arg == "--q8-attention-output" || arg == "--no-q8-attention-output" {
            q8_attention_output = Some(arg == "--q8-attention-output");
        } else if arg == "--q8-attention-input" || arg == "--no-q8-attention-input" {
            q8_attention_input = Some(arg == "--q8-attention-input");
        } else if arg == "--no-bf16-residual-mix" {
            bf16_residual_mix = false;
        } else if arg == "--no-q8-output-head" {
            q8_output_head = false;
        } else if arg == "--no-q8-engram" {
            q8_engram = false;
        } else if arg == "--no-paired-attention-input" {
            paired_attention_input = false;
        } else if arg == "--no-fused-attention-input" {
            fused_attention_input = false;
        } else if arg == "--chain-attention-input" {
            chained_attention_input = true;
        } else if arg == "--gpu-attention" || arg == "--no-gpu-attention" {
            gpu_attention = Some(arg == "--gpu-attention");
        } else if arg == "--fp16-kv" || arg == "--no-fp16-kv" {
            fp16_kv = Some(arg == "--fp16-kv");
        } else if arg == "--k-tensor-prefill" {
            k_tensor_prefill = true;
        } else if arg == "--tensor-core-prefill" {
            tensor_prefill = true;
            gpu_residual_prefill = true;
            gpu_residual = true;
            paired_gpu_attention = true;
        } else if arg == "--paired-gpu-attention" {
            paired_gpu_attention = true;
        } else if arg == "--gpu-residual" || arg == "--gpu-residual-prefill" {
            gpu_residual = true;
            gpu_residual_prefill |= arg == "--gpu-residual-prefill";
        } else if arg == "--tiled-gpu-attention" {
            tiled_attention = true;
        } else if arg == "--context" {
            context = args
                .next()
                .and_then(|arg| arg.to_str()?.parse().ok())
                .filter(|length| (CONTEXT..=MAX_CONTEXT).contains(length))
                .ok_or_else(|| {
                    format!("--context requires an integer from {CONTEXT} to {MAX_CONTEXT}")
                })?;
        } else if arg == "--prefill-chunk" {
            prefill_chunk = args
                .next()
                .and_then(|arg| arg.into_string().ok())
                .ok_or("--prefill-chunk requires an integer from 1 to 128, 256, 512, 1024, 2048, 4096, 8192 or 16384")?
                .parse()?;
            if !crate::models::config::valid_prefill_chunk(prefill_chunk) {
                return Err(
                    "--prefill-chunk requires an integer from 1 to 128, 256, 512, 1024, 2048, 4096, 8192 or 16384"
                        .into(),
                );
            }
        } else if arg == "--disk-keep" {
            disk_keep = args
                .next()
                .and_then(|s| s.to_str()?.parse().ok())
                .filter(|n| (1..=super::TOP_EXPERTS).contains(n))
                .ok_or("--disk-keep requires a rank from 1 to 6")?;
        } else if arg == "--disk-skip-below" {
            disk_skip_below = Some(
                args.next()
                    .and_then(|s| s.to_str()?.parse::<f32>().ok())
                    .filter(|v| (0.0..=1.0).contains(v))
                    .ok_or("--disk-skip-below requires a fraction from 0 to 1")?,
            );
        } else if arg == "--max-cold-share" || arg == "--tail-skip-w" {
            let share = args
                .next()
                .and_then(|s| s.to_str()?.parse::<f32>().ok())
                .filter(|share| (0.0..=0.15).contains(share))
                .ok_or_else(|| {
                    format!(
                        "{} requires a fraction from 0 to 0.15",
                        arg.to_string_lossy()
                    )
                })?;
            if arg == "--tail-skip-w" {
                tail_skip_w = Some(share);
            } else {
                max_cold_share = Some(share);
            }
        } else if arg == "--prefill-experts" || arg == "--decode-experts" {
            let count = args
                .next()
                .and_then(|s| s.to_str()?.parse::<usize>().ok())
                .filter(|n| (1..=super::TOP_EXPERTS).contains(n))
                .ok_or_else(|| format!("{} requires 1 to 6", arg.to_string_lossy()))?;
            if arg == "--decode-experts" {
                decode_experts = count;
            } else {
                prefill_experts = count;
            }
        } else if arg == "--ssd-skip-coverage-pct" {
            ssd_skip_coverage_pct = args
                .next()
                .and_then(|v| v.to_str()?.parse::<u32>().ok())
                .filter(|&n| n <= 100)
                .ok_or("--ssd-skip-coverage-pct requires 0 to 100")?;
        } else if arg == "--ssd-tail-keep" || arg == "--host-tail-keep" {
            let count = args
                .next()
                .and_then(|s| s.to_str()?.parse::<usize>().ok())
                .filter(|&n| n < super::TOP_EXPERTS)
                .ok_or("tail rank requires 0 to 5")?;
            if arg == "--host-tail-keep" {
                host_tail_keep = count;
            } else {
                ssd_tail_keep = count;
            }
        } else if arg == "--bos-policy" {
            bos_policy = args
                .next()
                .as_deref()
                .and_then(|s| s.to_str())
                .and_then(BosPolicy::parse)
                .ok_or("--bos-policy requires model, space, or omit")?;
        } else if arg == "--expert-mode" {
            expert_mode = Some(
                match args.next().as_deref().and_then(|mode| mode.to_str()) {
                    Some("fp32") => ExpertMode::Fp32,
                    Some("q8") => ExpertMode::Q8,
                    Some("q8-skip-weakest") => ExpertMode::Q8SkipWeakest,
                    _ => return Err("--expert-mode requires fp32, q8, or q8-skip-weakest".into()),
                },
            );
        } else if arg == "--q8-experts" {
            expert_mode = Some(ExpertMode::Q8);
        } else if arg == "--legacy-expert-q8" {
            legacy_expert_q8 = true;
        } else if arg == "--trigram-draft" {
            trigram_draft = true;
        } else if arg == "--adaptive-ngram" {
            adaptive_ngram = true;
        } else if arg == "--split-q6-attention" {
            split_q6 = true;
        } else if arg == "--compact-q4" {
            compact_q4 = true;
        } else if arg == "--dspark-gumbel" {
            dspark_gumbel = true;
        } else if arg == "--dspark-resident-only" {
            dspark_resident_only = true;
        } else if arg == "--auto-verify" {
            auto_verify = true;
        } else if arg == "--fast-verify" {
            fast_verify = true;
        } else if arg == "--cost-draft" {
            cost_draft = true;
        } else if arg == "--route-history" {
            route_history = true;
        } else if arg == "--layer-lookahead" {
            layer_lookahead = true;
        } else if arg == "--iq-reuse" {
            iq_reuse = true;
        } else if arg == "--wide-iq-gate" {
            wide_iq_gate = true;
        } else if arg == "--cluster-index" {
            cluster_index = true;
        } else if arg == "--adaptive-verification" {
            adaptive_verification = true;
        } else if arg == "--dspark-skip-lone-ssd" {
            skip_lone_ssd = true;
        } else if arg == "--sparse-prefill" {
            sparse_prefill = true;
        } else if arg == "--prompt-skip" {
            prompt_skip = true;
        } else if arg == "--skip-interior" {
            skip_interior = true;
        } else if arg == "--rebuild-upper-cache" {
            rebuild_upper_cache = true;
        } else if arg == "--wmma-experts" {
            wmma_experts = true;
        } else if arg == "--wmma-dense" {
            wmma_dense = true;
        } else if arg == "--wmma-scores" {
            wmma_scores = true;
        } else if arg == "--wmma-index" {
            wmma_index = true;
        } else if arg == "--wmma-attention" {
            wmma_attention = true;
        } else if arg == "--fp16-index" {
            fp16_index = true;
        } else if arg == "--cpu-expert" {
            cpu_expert = true;
        } else if arg == "--auto-expert-gemm" {
            auto_expert_gemm = true;
        } else if arg == "--ngram-draft" {
            let width: usize = args
                .next()
                .and_then(|arg| arg.into_string().ok())
                .ok_or("--ngram-draft requires an integer from 0 to 8")?
                .parse()?;
            ngram_draft = Some(width);
            if width > 8 {
                return Err("--ngram-draft requires an integer from 0 to 8".into());
            }
        } else if arg == "--ple" {
            if ple_path.is_some() {
                return Err("duplicate --ple".into());
            }
            ple_path = Some(
                args.next()
                    .ok_or("--ple requires a standalone Engram GGUF")?,
            );
        } else if arg == "--dspark" {
            if draft_path.is_some() {
                return Err("pass --dspark only once".into());
            }
            draft_path = Some(args.next().ok_or("--dspark requires a draft GGUF path")?);
        } else if arg == "--dspark-cumulative" {
            cumulative = true;
        } else if arg == "--dspark-confidence" {
            draft_confidence = Some(
                args.next()
                    .and_then(|arg| arg.to_str()?.parse::<f32>().ok())
                    .filter(|value| (0.0..=1.0).contains(value))
                    .ok_or("--dspark-confidence requires a number from 0 to 1")?,
            );
        } else if arg == "--dspark-cold-count" || arg == "--dspark-skip-from" {
            let (slot, max) = if arg == "--dspark-cold-count" {
                (&mut cold_count, EXPERTS - 1)
            } else {
                (&mut skip_from, super::TOP_EXPERTS)
            };
            *slot = Some(
                args.next()
                    .and_then(|v| v.to_str()?.parse::<usize>().ok())
                    .filter(|v| (1..=max).contains(v))
                    .ok_or_else(|| {
                        format!(
                            "{} requires an integer from 1 to {max}",
                            arg.to_string_lossy()
                        )
                    })?,
            );
        } else if arg == "--resident-exchange-slots" {
            resident_exchange_slots = Some(
                args.next()
                    .and_then(|s| s.to_str()?.parse::<usize>().ok())
                    .filter(|n| (1..=EXPERTS).contains(n))
                    .ok_or("invalid --resident-exchange-slots")?,
            );
        } else if arg == "--dspark-width" {
            max_draft_width = Some(
                args.next()
                    .and_then(|arg| arg.to_str()?.parse::<usize>().ok())
                    .filter(|value| (1..=dspark::BLOCK).contains(value))
                    .ok_or("--dspark-width requires an integer from 1 to 5")?,
            );
        } else if arg == "--dspark-backoff" {
            max_draft_backoff = Some(
                args.next()
                    .and_then(|arg| arg.to_str()?.parse::<usize>().ok())
                    .filter(|&value| value <= CONTEXT)
                    .ok_or_else(|| {
                        format!("--dspark-backoff requires an integer from 0 to {CONTEXT}")
                    })?,
            );
        } else if arg == "--fuse-expert-gate-up" || arg == "--no-fuse-expert-gate-up" {
            fused_expert_gate_up = Some(arg == "--fuse-expert-gate-up");
        } else if arg == "--wave32-matvec" || arg == "--no-wave32-matvec" {
            wave32_matvec = Some(arg == "--wave32-matvec");
        } else if arg == "--vram-cache-mib"
            || arg == "--vram-headroom-mib"
            || arg == "--adaptive-iq-mib"
            || arg == "--host-headroom-mib"
            || arg == "--host-expert-cache-mib"
            || arg == "--dspark-cache-mib"
            || arg == "--dspark-host-cache-mib"
        {
            let option = arg.to_string_lossy();
            let mib: usize = args
                .next()
                .and_then(|arg| arg.to_str()?.parse().ok())
                .ok_or_else(|| format!("{option} requires a nonnegative integer"))?;
            let bytes = mib
                .checked_mul(1 << 20)
                .ok_or_else(|| format!("{option} is too large"))?;
            if arg == "--vram-cache-mib" {
                cache_limit = Some(bytes);
            } else if arg == "--vram-headroom-mib" {
                if mib < 256 {
                    return Err("--vram-headroom-mib requires at least 256 MiB".into());
                }
                vram_headroom = Some(bytes);
            } else if arg == "--host-headroom-mib" {
                if mib < 9216 || !cfg!(feature = "hip") {
                    return Err("--host-headroom-mib requires HIP and at least 9216 MiB".into());
                }
                host_headroom = Some(bytes);
            } else if arg == "--dspark-cache-mib" {
                draft_cache = Some(bytes);
            } else if arg == "--dspark-host-cache-mib" {
                draft_host_cache = Some(bytes);
            } else if arg == "--adaptive-iq-mib" {
                adaptive_iq = bytes;
            } else {
                host_cache_limit = bytes;
            }
        } else if arg == "--expert-profile"
            || arg == "--expert-profile-out"
            || arg == "--dspark-cold-map"
        {
            let slot = if arg == "--expert-profile" {
                &mut placements
            } else if arg == "--dspark-cold-map" {
                &mut cold_map
            } else {
                &mut counts_output
            };
            if slot.is_some() {
                return Err(format!("pass {} only once", arg.to_string_lossy()).into());
            }
            *slot = Some(args.next().ok_or("expert profile option requires a path")?);
        } else {
            if vector.is_some() {
                return Err("pass --uncensor only once".into());
            }
            vector = Some(
                args.next()
                    .ok_or("--uncensor requires an ABL1 vector path")?,
            );
        }
    }
    if (wmma_experts || wmma_dense || wmma_attention || wmma_scores || wmma_index)
        && !cfg!(feature = "hip")
    {
        return Err("WMMA requires gfx1201".into());
    }
    if wave32_matvec == Some(true) && !cfg!(feature = "hip") {
        return Err("--wave32-matvec requires a HIP build for gfx1201".into());
    }
    if adaptive_ngram && trigram_draft {
        return Err("--trigram-draft conflicts with --adaptive-ngram".into());
    }
    let ngram_draft = ngram_draft.unwrap_or(if adaptive_ngram || trigram_draft {
        5
    } else {
        0
    });
    if ngram_draft > 0 && counts_output.is_some() {
        return Err("--ngram-draft and --expert-profile-out cannot be used together".into());
    }
    if draft_path.is_some() && counts_output.is_some() {
        return Err("--dspark and --expert-profile-out cannot be used together".into());
    }
    if draft_cache.is_some() && draft_path.is_none() {
        return Err("--dspark-cache-mib requires --dspark".into());
    }
    if draft_host_cache.is_some() && draft_path.is_none() {
        return Err("--dspark-host-cache-mib requires --dspark".into());
    }
    if compact_q4 && split_q6 {
        return Err("--split-q6-attention conflicts with --compact-q4".into());
    }
    if (compact_q4 || split_q6)
        && (!cfg!(feature = "cuda")
            || cache_limit == Some(0)
            || gpu_attention == Some(false)
            || !grouped_attention_output
            || q8_attention_input == Some(false)
            || q8_attention_output == Some(false))
    {
        return Err("attention repacking requires CUDA and resident Q8_1 attention".into());
    }
    if dspark_gumbel && (draft_path.is_none() || !serving) {
        return Err("--dspark-gumbel requires the server and --dspark".into());
    }
    if cumulative && draft_path.is_none() {
        return Err("--dspark-cumulative requires --dspark".into());
    }
    if draft_confidence.is_some() && draft_path.is_none() {
        return Err("--dspark-confidence requires --dspark".into());
    }
    if max_draft_width.is_some() && draft_path.is_none() {
        return Err("--dspark-width requires --dspark".into());
    }
    if max_draft_backoff.is_some() && draft_path.is_none() {
        return Err("--dspark-backoff requires --dspark".into());
    }
    let max_draft_backoff = max_draft_backoff.unwrap_or(DEFAULT_DSPARK_BACKOFF);
    let draft_confidence = draft_confidence.unwrap_or(dspark::DEFAULT_CONFIDENCE);
    if draft_path.is_some() && cache_limit == Some(0) {
        return Err("DSpark requires a nonzero target VRAM cache budget".into());
    }
    if gpu_attention == Some(false)
        && (paired_gpu_attention || fp16_kv == Some(true) || q8_attention_input == Some(true))
    {
        return Err("--no-gpu-attention conflicts with --paired-gpu-attention, --fp16-kv or --q8-attention-input".into());
    }
    if tiled_attention && (gpu_attention == Some(false) || fp16_kv == Some(false)) {
        return Err("--tiled-gpu-attention requires GPU attention and FP16 KV".into());
    }
    let expert_mode = if cache_limit == Some(0) {
        if expert_mode.is_some_and(|mode| mode != ExpertMode::Fp32) {
            return Err("Q8 expert modes require a nonzero VRAM cache budget".into());
        }
        ExpertMode::Fp32
    } else {
        expert_mode.unwrap_or_default()
    };
    if gpu_residual && (gpu_attention == Some(false) || expert_mode == ExpertMode::Fp32) {
        return Err("--gpu-residual requires GPU attention and Q8 experts".into());
    }
    if host_cache_limit > 0 {
        if placements.is_none() {
            return Err("--host-expert-cache-mib requires --expert-profile".into());
        }
        if expert_mode == ExpertMode::Fp32 {
            return Err(
                "--host-expert-cache-mib requires a Q8 expert mode with a VRAM cache".into(),
            );
        }
    }
    if prefill_chunk > CONTEXT && (gpu_residual_prefill || context < prefill_chunk) {
        return Err("wide prefill requires host residual prefill and context >= chunk".into());
    }
    if tensor_prefill
        && (!cfg!(feature = "cuda")
            || prefill_chunk < 8
            || q8_attention_input == Some(false)
            || q8_attention_output == Some(false)
            || !grouped_attention_output)
    {
        return Err(
            "--tensor-core-prefill requires CUDA, --prefill-chunk >= 8 and grouped Q8 attention"
                .into(),
        );
    }
    if stats_output.is_some()
        && (mode != InputMode::Batch
            || serving
            || stream_tokenizer.is_some()
            || counts_output.is_some()
            || resident_experts_only
            || draft_path.is_some()
            || ngram_draft > 0
            || prompt_skip
            || prefill_experts != super::TOP_EXPERTS
            || disk_keep != super::TOP_EXPERTS
            || expert_mode != ExpertMode::Q8
            || max_cold_share.is_some())
    {
        return Err("--expert-stats-out requires offline batch, full Q8 routing, no prompt skip, no speculative decoding or count output".into());
    }
    super::super::config::validate_cold_policy(
        skip_from.is_some(),
        cold_count.is_some(),
        placements.is_some(),
        draft_path.is_some(),
        cold_map.is_some(),
        ssd_tail_keep > 0 && decode_experts == super::TOP_EXPERTS,
    )?;
    if skip_from.is_some() && expert_mode != ExpertMode::Q8 {
        return Err("--dspark-skip-from requires Q8 expert mode".into());
    }
    if prefill_experts < super::TOP_EXPERTS
        && (expert_mode != ExpertMode::Q8 || cache_limit == Some(0) || max_cold_share.is_some())
    {
        return Err("--prefill-experts below 6 requires cached Q8 without --max-cold-share".into());
    }
    if decode_experts < super::TOP_EXPERTS && ssd_tail_keep == 0 {
        return Err("--decode-experts below 6 requires --ssd-tail-keep".into());
    }
    if ssd_skip_coverage_pct != 0 && ssd_tail_keep == 0 {
        return Err("--ssd-skip-coverage-pct requires --ssd-tail-keep".into());
    }
    if host_tail_keep > 0 && !(1..=host_tail_keep).contains(&ssd_tail_keep) {
        return Err("--host-tail-keep requires 1 <= --ssd-tail-keep <= --host-tail-keep".into());
    }
    if ssd_tail_keep > 0 {
        if expert_mode != ExpertMode::Q8
            || !gpu_residual
            || max_cold_share.is_some()
            || tail_skip_w.is_some_and(|v| v > 0.)
        {
            return Err(
                "--ssd-tail-keep requires Q8 and --gpu-residual without other pruning".into(),
            );
        }
        tail_skip_w = Some(0.);
    }
    if tail_skip_w.is_some_and(|v| v > 0.0)
        && (expert_mode != ExpertMode::Q8 || max_cold_share.is_some())
    {
        return Err("--tail-skip-w requires cached Q8 without --max-cold-share".into());
    }
    if super::super::config::disk_policy_active(
        disk_keep,
        disk_skip_below,
        expert_mode == ExpertMode::Q8 && cache_limit != Some(0),
        max_cold_share.is_some_and(|v| v > 0.),
    )? {
        if tail_skip_w.is_some_and(|v| v > 0.0) {
            return Err("--disk-keep conflicts with --tail-skip-w".into());
        }
        tail_skip_w = Some(0.0);
    }
    if max_cold_share.is_some() {
        tail_skip_w = Some(0.0);
    }
    let max_cold_share = max_cold_share.unwrap_or(0.0);
    let disk_skip_below = disk_skip_below.unwrap_or(1.0);
    if max_cold_share > 0.0 && expert_mode != ExpertMode::Q8 {
        return Err("--max-cold-share requires Q8 with all six routes".into());
    }
    if compact_cold_experts
        && (!resident_experts_only
            || placements.as_deref().map(Path::new)
                != Some(Path::new(crate::models::config::IQ1_S_PROFILE)))
    {
        return Err("--compact-cold-experts requires resident-only mode and the builtin:hayase-1214-iq1-s profile".into());
    }
    if resident_experts_only
        && (!cfg!(feature = "cuda")
            || !warm_expert_cache
            || !gpu_residual
            || expert_mode != ExpertMode::Q8
            || layer_lookahead
            || host_cache_limit > 0
            || draft_host_cache.is_some_and(|n| n > 0)
            || rebuild_upper_cache)
    {
        return Err("--resident-experts-only requires CUDA warm preload, Q8 and GPU residual, without host experts, layer lookahead or upper cache rebuild".into());
    }
    if warm_expert_cache && (!direct_expert_reads || placements.is_none()) {
        return Err(
            "--warm-expert-cache requires --direct-expert-reads and --expert-profile".into(),
        );
    }
    if prefetch_engram && !gpu_residual {
        return Err("--prefetch-engram requires --gpu-residual".into());
    }
    if populate_host_pages && !host_expert_file_pages {
        return Err("--populate-host-pages requires --host-expert-file-pages".into());
    }
    if expert_mirror.is_some() && (!io_uring || !cfg!(feature = "hip")) {
        return Err("--expert-mirror requires HIP and --io-uring".into());
    }
    if io_uring
        && ((cfg!(feature = "cuda") && !direct_expert_reads)
            || expert_mode == ExpertMode::Fp32
            || cache_limit == Some(0))
    {
        return Err(
            "--io-uring requires cached Q8 experts and --direct-expert-reads on CUDA only".into(),
        );
    }
    if direct_expert_reads {
        if cfg!(feature = "hip") && (!io_uring || host_expert_file_pages || warm_expert_cache) {
            return Err("HIP --direct-expert-reads requires --io-uring without file-backed host pages or warm preload".into());
        }
        if expert_mode == ExpertMode::Fp32 || cache_limit == Some(0) {
            return Err("--direct-expert-reads requires cached Q8 experts".into());
        }
        weight_read_threads.get_or_insert(3);
    }
    if host_expert_file_pages {
        if !cfg!(feature = "hip") {
            return Err("--host-expert-file-pages requires a HIP build for gfx1201".into());
        }
        if host_cache_limit == 0 {
            return Err(
                "--host-expert-file-pages requires a positive --host-expert-cache-mib".into(),
            );
        }
    }
    if serving && (stream_tokenizer.is_none() || trace_content) {
        return Err("server requires --stream-json TOKENIZER and disables trace-content".into());
    }
    if reuse_prefix && (stream_tokenizer.is_none() || context <= 512 || profile || timing) {
        return Err("--reuse-prefix requires --stream-json, context >512 and no tracing".into());
    }
    #[cfg(feature = "teacher-bench")]
    if teacher_dir.is_some()
        && (mode != InputMode::Batch
            || stream_tokenizer.is_some()
            || profile
            || context < teacher::ROWS
            || limit > teacher::ROWS - teacher::PREFIX
            || counts_output.is_some())
    {
        return Err("teacher benchmark requires batch mode, context >=2048, max_tokens <=128 and no streaming, trace or profile output".into());
    }
    if limit > context {
        return Err(format!("output token limit exceeds the {context}-token context").into());
    }
    if mode == InputMode::Batch && args.peek().is_some() {
        return Err("--ds41-batch reads JSON token arrays from standard input".into());
    }
    let mut trace = (profile || timing).then(|| Trace {
        request: None,
        started: Instant::now(),
        read_bytes: None,
        content: trace_content,
        detail: profile,
    });
    let opened = trace.as_ref().map(|_| Instant::now());
    let mut model = Gguf::open(Path::new(&path))?;
    if let Some(path) = ple_path {
        model.attach_tensor(Path::new(&path), "per_layer_token_embd.weight")?;
    }
    let model_open_ns = opened.map(|started| started.elapsed().as_nanos() as u64);
    if let Some(trace) = &trace {
        trace.emit(
            "start",
            json!({
                "engine_version": env!("CARGO_PKG_VERSION"),
                "architecture": std::env::consts::ARCH,
                "backend": if cfg!(feature = "hip") { "hip" } else { "cuda" },
                "model": trace_model(model.metadata.get("general.version").and_then(Value::as_str)),
                "context_limit": context,
                "input_kind": mode.name(),
                "abl1": vector.is_some(),
                "content": trace.content,
            }),
        )?;
    }
    let bos = token_id(&model, "tokenizer.ggml.bos_token_id")?;
    let eos = token_id(&model, "tokenizer.ggml.eos_token_id")?;
    let mut prompt = bos_policy.start(bos);
    let mut input_text = None;
    let tokenizer = if mode == InputMode::Text {
        let path = args
            .next()
            .ok_or("pass the official DS tokenizer.json path")?;
        let user_text = args.next().ok_or("pass a text prompt")?;
        if args.next().is_some() {
            return Err("quote the text prompt as one argument".into());
        }
        let tokenizer = Tokenizer::from_file(path)?;
        let encoding =
            tokenizer.encode(user_text.to_str().ok_or("prompt must be UTF-8")?, false)?;
        prompt.extend_from_slice(encoding.get_ids());
        if trace_content {
            input_text = Some(user_text);
        }
        Some(tokenizer)
    } else {
        for id in args {
            prompt.push(id.to_str().ok_or("expected a decimal token ID")?.parse()?);
        }
        None
    };
    if mode != InputMode::Batch && prompt.is_empty() {
        return Err("empty prompt after applying BOS policy".into());
    }
    if prompt.len() > context {
        return Err(format!("input exceeds the {context}-token context").into());
    }
    let placements = placements
        .as_deref()
        .map(|path| routing_profile::read(&model, Path::new(path)))
        .transpose()?;
    if placements
        .as_ref()
        .is_some_and(|p| p.cache_profile().global_order.is_some())
        && (layer_lookahead || adaptive_iq > 0)
    {
        return Err(
            "layer lookahead and adaptive IQ require an expert profile with measured counts".into(),
        );
    }
    let cold_experts = if let Some(path) = cold_map {
        Some(routing_profile::VerificationFilter::AfterTail(
            routing_profile::ColdExperts::read_map(Path::new(&path))?,
        ))
    } else {
        skip_from.zip(cold_count).map(|(rank, count)| {
            routing_profile::VerificationFilter::Replace(
                rank,
                placements
                    .as_ref()
                    .expect("validated profile")
                    .coldest(count),
            )
        })
    };
    let draft_weights = draft_path
        .as_deref()
        .map(|path| dspark::DraftCheckpoint::open(Path::new(path)))
        .transpose()?;
    // Reserve the draft before target cache placement so the target cannot consume its budget.
    let mut drafter = draft_weights
        .as_ref()
        .map(|checkpoint| {
            checkpoint.drafter_for_context(
                draft_cache.unwrap_or(1241 << 20),
                context,
                warm_expert_cache,
            )
        })
        .transpose()?;
    if let Some(draft) = &mut drafter
        && let Some(limit) = draft_host_cache.filter(|&limit| limit != 0)
    {
        draft.reserve_host_experts(limit, weight_read_threads, weight_copy_stream)?;
    }
    if dspark_resident_only {
        drafter
            .as_mut()
            .ok_or("--dspark-resident-only requires --dspark")?
            .enable_resident_only()?;
    }
    let mut cache_profile = placements
        .as_ref()
        .map_or_else(Default::default, routing_profile::Profile::cache_profile);
    if resident_exchange_slots.is_some()
        && (!cfg!(feature = "hip")
            || cache_profile.global_order.is_none()
            || cache_profile.placement.is_some()
            || host_cache_limit == 0
            || host_expert_file_pages
            || !direct_expert_reads
            || warm_expert_cache)
    {
        return Err("--resident-exchange-slots requires HIP, a global expert profile, direct reads and an anonymous host cache without warm preload".into());
    }
    cache_profile.resident_exchange_slots = resident_exchange_slots;
    cache_profile.warm = warm_expert_cache;
    #[cfg(feature = "cuda")]
    if compact_cold_experts {
        cache_profile.cold_steps = Some(routing_profile::IQ1_S_STEPS);
    }
    #[cfg(feature = "cuda")]
    if warm_expert_cache && draft_weights.is_some() {
        use crate::packed_gpu::WarmPolicy;
        cache_profile.warm_policy = if reuse_prefix {
            WarmPolicy::Session
        } else {
            WarmPolicy::Independent
        };
    }
    if wmma_attention {
        tiled_attention = true;
    }
    let sampler = serving
        .then(|| crate::packed_gpu::Sampler::reserve(super::VOCAB))
        .transpose()?;
    #[cfg(feature = "cuda")]
    let compact_plan = if compact_q4 || split_q6 {
        let mut names: Vec<_> = (0..super::LAYERS)
            .flat_map(|layer| {
                [
                    "attn_q_b.weight",
                    "attn_output_a.weight",
                    "attn_output_b.weight",
                ]
                .map(|role| super::block(layer, role))
            })
            .collect();
        let split = split_q6;
        if split {
            names.retain(|name| {
                model
                    .tensor(name)
                    .is_ok_and(|t| t.kind == crate::gguf::TensorType::Q6K)
            });
        }
        let head = (!split && drafter.is_some() && q8_output_head).then_some("output.weight");
        if let Some(name) = head {
            names.push(name.to_string());
        }
        Some((
            crate::packed_gpu::compact::Compact::reserve(
                &model,
                &names,
                split,
                resident_experts_only,
            )?,
            names,
            head,
        ))
    } else {
        None
    };
    let mut engine = DeepSeek41::with_cache_budget(
        &model,
        WeightCacheBudget {
            limit: cache_limit,
            headroom: vram_headroom,
            #[cfg(feature = "cuda")]
            direct_threads: weight_read_threads.filter(|_| direct_expert_reads),
        },
        cache_profile,
        expert_mode,
        bf16_residual_mix,
        context,
        fp16_index,
    )?;
    engine.gpu.sampler = sampler;
    if let Some(sampler) = &mut engine.gpu.sampler {
        sampler.shared_gumbel = dspark_gumbel;
    }
    if cpu_expert && !gpu_residual {
        return Err("--cpu-expert requires --gpu-residual".into());
    }
    if auto_expert_gemm {
        #[cfg(feature = "hip")]
        engine.gpu.enable_auto_gemm(super::DIM, super::WIDTH)?;
        #[cfg(feature = "cuda")]
        return Err("auto expert GEMM requires gfx1201".into());
    }
    engine.gpu.cpu_expert = cpu_expert;
    if iq_reuse && !cfg!(feature = "hip") {
        return Err("IQ reuse requires HIP".into());
    }
    if wide_iq_gate && (!cfg!(feature = "hip") || !wmma_experts) {
        return Err("--wide-iq-gate requires HIP and --wmma-experts".into());
    }
    engine.gpu.wide_iq_gate = wide_iq_gate;
    engine.gpu.iq_reuse = iq_reuse;
    engine.gpu.wmma_experts = wmma_experts;
    engine.gpu.wmma_dense = wmma_dense;
    if k_tensor_prefill {
        #[cfg(feature = "hip")]
        return Err("--k-tensor-prefill requires CUDA".into());
        #[cfg(feature = "cuda")]
        {
            engine.gpu.k_tensor_prefill = true;
        }
    }
    engine.gpu.wmma_scores = wmma_scores;
    engine.gpu.wmma_index = wmma_index;
    engine.gpu.wmma_attention = wmma_attention;
    engine.dspark_cold_experts = cold_experts;
    engine.fast_verify = fast_verify;
    engine.auto_verify = auto_verify;
    if cost_draft && draft_weights.is_none() {
        return Err("--cost-draft requires --dspark".into());
    }
    if route_history {
        engine.gpu.enable_route_history()?;
    }
    if layer_lookahead {
        if !gpu_residual || prefill_chunk < super::prefill::LOOKAHEAD_MIN {
            return Err("--layer-lookahead requires GPU residuals and prefill width >= 2048 (HIP) or 512 (CUDA)".into());
        }
        if cfg!(feature = "hip") && (!io_uring || !expert_read_ahead) {
            return Err("--layer-lookahead requires HIP io-uring and expert read ahead".into());
        }
        engine.enable_lookahead(cache_profile.counts)?;
    }
    if cluster_index {
        engine
            .index
            .as_mut()
            .ok_or("cluster index requires long context")?
            .enable_clusters();
    }
    if sparse_prefill
        && (!cfg!(feature = "hip")
            || !gpu_router
            || !gpu_residual
            || prefill_experts != super::TOP_EXPERTS
            || expert_mode != ExpertMode::Q8
            || max_cold_share > 0.0
            || disk_keep != super::TOP_EXPERTS
            || prefill_chunk < 512)
    {
        return Err(
            "sparse_prefill requires HIP Q8, GPU residual and router, and full routing".into(),
        );
    }
    if adaptive_verification && !cfg!(feature = "hip") {
        return Err("adaptive_verification requires HIP".into());
    }
    engine.adaptive_verification = adaptive_verification;
    engine.skip_lone_ssd = skip_lone_ssd;
    engine.sparse_prefill = sparse_prefill;
    engine.prompt_skip = prompt_skip;
    engine.rebuild_upper_cache = rebuild_upper_cache;
    if let Some(checkpoint) = &draft_weights {
        engine.enable_dspark_capture(checkpoint)?;
    }
    if ssd_tail_keep > 0 && engine.gpu.routed_cache_slots() == 0 {
        return Err("--ssd-tail-keep requires a routed cache".into());
    }
    engine.decode_experts = decode_experts;
    engine.prefill_experts = prefill_experts;
    engine.ssd_tail_keep = ssd_tail_keep;
    engine.host_tail_keep = host_tail_keep;
    engine.ssd_skip_coverage_pct = ssd_skip_coverage_pct;
    if let Some(share) = tail_skip_w {
        engine = engine.with_tail_skip_w(share)?;
    }
    if max_cold_share > 0.0 {
        engine = engine.with_max_cold_share(max_cold_share)?;
    }
    engine.set_disk_tail(disk_keep, disk_skip_below)?;
    if legacy_expert_q8 {
        engine.gpu.use_legacy_expert_q8();
    }
    if weight_copy_stream {
        engine.gpu.enable_weight_copy_stream()?;
    }
    if prefetch_engram {
        engine.engram.hints = Some(super::engram_prefetch::Hints::new(&model)?);
    }
    #[cfg(feature = "hip")]
    {
        engine.gpu.populate_host_pages = populate_host_pages;
        if direct_expert_reads {
            engine.gpu.open_direct_shards(engine.model)?;
        }
    }
    if io_uring {
        #[cfg(feature = "cuda")]
        engine.gpu.enable_fixed_reads()?;
        #[cfg(feature = "hip")]
        {
            engine = engine.with_io_uring(expert_mirror.as_deref())?;
        }
    } else if expert_read_ahead {
        engine = engine.with_expert_read_ahead()?;
    }
    if let Some(threads) = weight_read_threads {
        engine = engine.with_weight_read_threads(threads)?;
    }
    #[cfg(feature = "cuda")]
    if layer_lookahead {
        engine.gpu.validate_direct_prediction()?;
    }
    if parallel_attention {
        engine = engine.with_parallel_attention()?;
    }
    if !grouped_attention_heads {
        engine = engine.without_grouped_attention_heads();
    }
    if resident_experts_first {
        engine = engine.with_resident_experts_first()?;
    }
    match fused_expert_gate_up {
        Some(true) => engine = engine.with_fused_expert_gate_up(),
        Some(false) => engine = engine.without_fused_expert_gate_up(),
        None => {}
    }
    if batch_resident_experts {
        engine = engine.with_resident_expert_batch()?;
    }
    if gpu_router {
        engine = engine.with_gpu_router()?;
    }
    if !grouped_attention_output {
        engine = engine.without_grouped_attention_output();
    }
    if q8_attention_output
        .unwrap_or(grouped_attention_output && engine.gpu.resident_weight_bytes() > 0)
    {
        engine = engine.with_q8_attention_output()?;
    }
    engine = engine.with_q8_dense_projections(q8_output_head, q8_engram)?;
    if drafter.is_some() {
        engine.enable_dspark_output_window()?;
    }
    if !paired_attention_input {
        engine = engine.without_paired_attention_input();
    }
    if !fused_attention_input {
        engine = engine.without_fused_attention_input();
    }
    if chained_attention_input {
        engine = engine.with_chained_attention_input()?;
    }
    #[cfg(feature = "hip")]
    if crate::models::config::use_aql_pairs(
        Path::new(&path),
        std::env::var("HAYASE_AQL_PAIRS").ok().as_deref(),
    ) {
        engine.gpu.enable_aql_pairs()?;
    }
    if tiled_attention {
        engine.gpu.enable_tiled_attention();
    }
    if gpu_attention != Some(false)
        && (gpu_attention == Some(true)
            || paired_gpu_attention
            || tiled_attention
            || gpu_residual
            || fp16_kv != Some(false)
            || q8_attention_input != Some(false))
    {
        engine = engine.with_attention_cache_precision(fp16_kv.unwrap_or(true))?;
        #[cfg(feature = "hip")]
        if engine.gpu.attention_cache_bytes() != 0
            && !cluster_index
            && crate::models::config::use_index_windows(
                Path::new(&path),
                std::env::var("HAYASE_INDEX_WINDOW").ok().as_deref(),
            )
        {
            engine.reserve_index_windows()?;
        }
        if fp16_kv == Some(true) && !engine.gpu.has_fp16_kv() {
            return Err("FP16 KV requires resident GPU attention".into());
        }
        if q8_attention_input.unwrap_or(engine.gpu.attention_cache_bytes() != 0) {
            engine = engine.with_q8_attention_input()?;
        }
    }
    #[cfg(feature = "cuda")]
    if let Some((plan, names, head)) = compact_plan {
        if engine.gpu.attention_cache_bytes() == 0 {
            return Err("attention repacking requires resident attention".into());
        }
        engine.gpu.install_compact(plan, &model, &names, head)?;
    }
    #[cfg(feature = "cuda")]
    if engine.q8_output_head {
        engine
            .gpu
            .prepare_output_q6(&model, "output.weight", super::DIM, super::VOCAB)?;
        if resident_experts_only {
            // The packed output projection handles every decode/verify width.
            // Keep room for a fallback row and all non-head projections.
            engine
                .gpu
                .trim_output_scratch(super::packed_weight_capacity(&model, 1)?)?;
        }
    }
    if context > 512 && !engine.gpu.has_fp16_kv() {
        return Err("long contexts require FP16 GPU attention".into());
    }
    if tiled_attention && engine.gpu.tiled_attention_bytes() == 0 {
        return Err(
            "--tiled-gpu-attention requires resident FP16 attention on gfx1201 or sm_121".into(),
        );
    }
    let dspark_width = if drafter.is_some() {
        max_draft_width.unwrap_or(dspark::BLOCK)
    } else {
        0
    };
    let draft_width = dspark_width.max(ngram_draft);
    // TideKV's layer-major schedule (https://arxiv.org/abs/2610.24499),
    // applied to expert uploads. Keep both residuals and all KV entries.
    let layer_pair = cfg!(feature = "hip")
        && std::env::var_os("HAYASE_LAYER_PAIR").as_deref() == Some("1".as_ref())
        && skip_interior
        && prefill_chunk >= 4096
        && context >= 2 * prefill_chunk
        && paired_gpu_attention
        && gpu_residual
        && bf16_residual_mix
        && expert_mode == ExpertMode::Q8
        && adaptive_iq == 0
        && !auto_expert_gemm;
    let workspace = if layer_pair {
        2 * prefill_chunk
    } else {
        prefill_chunk.max(draft_width + 1)
    };
    if gpu_residual {
        let rows = if gpu_residual_prefill
            || (paired_gpu_attention && prefill_chunk > CONTEXT && bf16_residual_mix)
        {
            workspace
        } else {
            draft_width + 1
        };
        engine = engine.with_gpu_residual(rows)?;
        engine.gpu_residual_prefill = gpu_residual_prefill;
    }
    if workspace > 1 {
        engine = if layer_pair {
            let mut paired = engine.reserve_prompt_rows(workspace)?;
            paired.gpu.set_prompt_chunk(prefill_chunk);
            paired
        } else {
            engine.with_prefill_chunk(workspace)?
        };
        if tensor_prefill {
            engine.gpu.reserve_attention_window(prefill_chunk, true)?;
        } else if paired_gpu_attention && engine.prefill_capacity() > 1 {
            engine = engine.with_paired_gpu_attention()?;
            #[cfg(feature = "cuda")]
            if engine.gpu.k_tensor_prefill && prefill_chunk >= 4096 {
                // On tighter budgets keep the smaller paired workspace.
                if let Err(e) = engine.gpu.reserve_attention_window(512, false) {
                    if e.kind() != io::ErrorKind::OutOfMemory {
                        return Err(e.into());
                    }
                }
            }
            #[cfg(feature = "hip")]
            if prefill_chunk > CONTEXT {
                // Prefer wider projections for 16K prompts. Retry the smaller
                // workspaces before giving up on machines with less free VRAM.
                for width in super::residual::PROJECTION_WINDOWS {
                    if (width > 128 && prefill_chunk < 16384)
                        || (width > super::residual::ORDERED_ROWS && !wmma_dense)
                    {
                        continue;
                    }
                    if let Err(e) = engine.gpu.reserve_attention_window(width, false) {
                        if width == super::residual::ORDERED_ROWS
                            || e.kind() != io::ErrorKind::OutOfMemory
                        {
                            return Err(e.into());
                        }
                    } else {
                        break;
                    }
                }
            }
        }
    }
    let capacity = prefill_chunk.min(engine.prefill_capacity());
    let ngram_draft = ngram_draft.min(engine.prefill_capacity() - 1);
    if engine.prefill_capacity() <= dspark_width {
        return Err("DSpark requires a nonzero target VRAM cache budget".into());
    }
    match wave32_matvec {
        Some(true) => engine = engine.with_wave32_matvec()?,
        Some(false) => engine = engine.with_shared_matvec(),
        None => {}
    }
    if counts_output.is_some() {
        engine.routing_counts = Some(vec![vec![0; EXPERTS]; LAYERS]);
    }
    if let Some(vector) = vector {
        engine = engine.with_abl1(Path::new(&vector))?;
    }
    if host_cache_limit > 0
        && let Some(profile) = &placements
    {
        engine.preload_host_experts(
            profile.host_counts(),
            host_cache_limit,
            host_headroom,
            host_expert_file_pages,
        )?;
    }
    if resident_exchange_slots.is_some() {
        let loaded = engine.gpu.preloaded_experts() + engine.gpu.preloaded_host_experts();
        if loaded != LAYERS * EXPERTS {
            return Err(format!("only {loaded} experts fit in VRAM and RAM; reduce --resident-exchange-slots or omit it").into());
        }
    }
    if adaptive_iq > 0 {
        let profile = placements
            .as_ref()
            .ok_or("adaptive IQ needs an expert profile")?;
        engine.gpu.enable_iq_tier(
            engine.model,
            &super::expert_tensor_names(),
            profile.host_counts(),
            adaptive_iq,
        )?;
    }
    #[cfg(feature = "hip")]
    if capacity >= super::engram_batch::MIN_ROWS && engine.gpu.wmma_dense && engine.q8_engram {
        engine.engram.batch_values =
            super::engram_batch::reserve(crate::packed_gpu::host_available());
    }
    if resident_experts_only || expert_io_stats {
        engine.monitor_expert_io(drafter.as_mut(), resident_experts_only, expert_io_stats)?;
    }
    if let Some(trace) = &mut trace {
        if trace.detail {
            engine.enable_profile()?;
        }
        let attention_precision = json!({
            "q_a_kv_q_b_activation": if engine.gpu.query_q8_bytes() > 0 { "q8_1_when_supported" } else { "fp32" },
            "output_a_output_b_activation": if engine.gpu.attention_output_q8_bytes() > 0 { "q8_1_when_supported" } else { "fp32" },
            "local_and_compressed_kv_storage": if engine.gpu.has_fp16_kv() { "fp16" } else { "fp32" },
        });
        let dense_precision = json!({
            "residual_mix_f32_weights_rounded_to_bf16": engine.gpu.rounded_bf16_weights(),
            "output_head_activation": if engine.q8_output_head { "q8_1" } else { "fp32" },
            "engram_activation": if engine.q8_engram { "q8_1_when_supported" } else { "fp32" },
        });
        let expert_q8_rounding = match (expert_mode, legacy_expert_q8) {
            (ExpertMode::Fp32, _) => "disabled",
            (_, true) => "legacy",
            (_, false) => "q8_1",
        };
        let Json::Object(mut ready) = json!({
            "model_open_ns": model_open_ns,
            "shards": model.shard_count(),
            "prompt_tokens": (mode != InputMode::Batch).then_some(prompt.len()),
            "output_limit": if mode == InputMode::Batch { limit } else { limit.min(context + 1 - prompt.len()) },
            "staging_buffer_bytes": engine.gpu.staging_buffer_bytes(),
            "resident_weight_bytes": engine.gpu.resident_weight_bytes(),
            "routed_cache_bytes": engine.gpu.routed_cache_bytes(),
            "expert_placement_applied": engine.gpu.expert_placement_applied(),
            "vram_headroom_bytes": vram_headroom,
            "preloaded_experts": engine.gpu.preloaded_experts(),
            "host_expert_cache_bytes": engine.gpu.host_expert_cache_bytes(),
            "host_expert_cache_backing": engine.gpu.host_expert_cache_backing(),
            "preloaded_host_experts": engine.gpu.preloaded_host_experts(),
            "pinned_weight_staging_bytes": engine.gpu.pinned_weight_staging_bytes(),
            "weight_copy_stream": engine.gpu.has_weight_copy_stream(),
            "gpu_router": engine.gpu.has_gpu_router(),
            "wave32_matvec": engine.gpu.has_wave32_matvec(),
            "expert_read_ahead_buffer_bytes": engine.gpu.expert_read_ahead_bytes(),
            "parallel_weight_read_threads": engine.gpu.weight_read_threads(),
            "direct_expert_reads": direct_expert_reads,
            "io_uring": io_uring,
            "prefetch_engram": prefetch_engram,
            "populate_host_pages": populate_host_pages,
            "populated_host_bytes": engine.gpu.populated_host_bytes(),
            "expert_mirror": expert_mirror.is_some(),
            "warm_expert_cache": warm_expert_cache,
            "parallel_attention": engine.parallel_attention,
            "grouped_attention_heads": engine.grouped_attention_heads,
            "resident_experts_first_bytes": engine.gpu.resident_experts_first_bytes(),
            "resident_expert_batch_bytes": engine.gpu.resident_expert_batch_bytes(),
            "fused_expert_gate_up": engine.gpu.has_fused_expert_gate_up(),
        }) else {
            unreachable!()
        };
        let Json::Object(precision_and_buffers) = json!({
            "grouped_attention_output": engine.grouped_attention_output,
            "q8_attention_output_bytes": engine.gpu.attention_output_q8_bytes(),
            "q8_attention_input_bytes": engine.gpu.query_q8_bytes(),
            "paired_attention_input": engine.paired_attention_input,
            "fused_attention_input": engine.gpu.has_fused_paired_projections(),
            "attention_query_norm_bytes": engine.gpu.query_norm_bytes(),
            "gpu_attention_cache_bytes": engine.gpu.attention_cache_bytes(),
            "gpu_residual_bytes": engine.gpu.residual_bytes(),
            "gpu_residual_prefill": engine.gpu_residual_prefill,
            "tensor_core_prefill": tensor_prefill,
            "k_tensor_prefill": k_tensor_prefill,
            "gpu_residual_directions_bytes": engine.gpu.residual_directions_bytes(),
            "fp16_kv": engine.gpu.has_fp16_kv(),
            "attention_precision": attention_precision,
            "dense_precision": dense_precision,
            "gpu_attention_pair_bytes": engine.gpu.attention_pair_bytes(),
            "tiled_attention_bytes": engine.gpu.tiled_attention_bytes(),
            "prefill_chunk": capacity,
            "layer_pair": layer_pair,
            "prefill_buffer_bytes": engine.gpu.prefill_bytes(),
        }) else {
            unreachable!()
        };
        ready.extend(precision_and_buffers);
        let Json::Object(policies) = json!({
            "trigram_draft": trigram_draft,
            "adaptive_ngram": adaptive_ngram,
            "dspark_resident_only": dspark_resident_only,
            "auto_verify": auto_verify,
            "fast_verify": fast_verify,
            "cost_draft": cost_draft,
            "route_history": route_history,
            "layer_lookahead": layer_lookahead,
            "iq_reuse": iq_reuse,
            "wide_iq_gate": wide_iq_gate,
            "cluster_index": cluster_index,
            "adaptive_verification": adaptive_verification,
            "dspark_skip_lone_ssd": skip_lone_ssd,
            "sparse_prefill": sparse_prefill,
            "prompt_skip": prompt_skip,
            "skip_interior": skip_interior,
            "rebuild_upper_cache": rebuild_upper_cache,
            "wmma_experts": wmma_experts,
            "wmma_dense": wmma_dense,
            "wmma_scores": wmma_scores,
            "wmma_index": wmma_index,
            "wmma_attention": wmma_attention,
            "fp16_index": fp16_index,
            "cpu_expert": cpu_expert,
            "auto_expert_gemm": auto_expert_gemm,
            "ngram_draft": ngram_draft,
            "dspark": drafter.as_ref().map(|draft| json!({
                "width": dspark_width,
                "min_confidence": draft_confidence,
                "cumulative": cumulative,
                "max_backoff_tokens": max_draft_backoff,
                "dense_weight_bytes": draft.weight_bytes(),
                "resident_expert_batch_bytes": draft.resident_expert_batch_bytes(),
                "expert_cache_bytes": draft.expert_cache_bytes(),
                "preloaded_experts": draft.preloaded_experts(),
                "host_expert_cache_bytes": draft.host_expert_cache_bytes(),
                "attention_pair_bytes": draft.attention_pair_bytes(),
            })),
            "expert_mode": expert_mode.name(),
            "max_cold_share": max_cold_share,
            "prefill_experts": prefill_experts,
            "decode_experts": decode_experts,
            "compact_q4": compact_q4,
            "split_q6_attention": split_q6,
            "ssd_tail_keep": ssd_tail_keep,
            "host_tail_keep": host_tail_keep,
            "ssd_skip_coverage_pct":ssd_skip_coverage_pct,
            "tail_skip_w": engine.tail_skip_w,
            "expert_q8_rounding": expert_q8_rounding,
            "q8_expert_buffer_bytes": engine.gpu.expert_q8_bytes(),
            "host_vector_bytes": engine.vectors.values().map(|value| size_of_val(value.as_slice())).sum::<usize>(),
            "host_engram_gate_bytes": engine.engram.gate_weights.iter().map(|value| size_of_val(value.as_slice())).sum::<usize>(),
        }) else {
            unreachable!()
        };
        ready.extend(policies);
        ready.insert("disk_keep".into(), json!(disk_keep));
        ready.insert("disk_skip_below".into(), json!(disk_skip_below));
        trace.emit("ready", Json::Object(ready))?;
    }
    if let Some(path) = stats_output {
        return Ok(super::routing_stats::collect(
            &mut engine,
            Path::new(&path),
            context,
        )?);
    }
    let settings = GenerationSettings {
        sampling: Default::default(),
        capacity,
        limit,
        eos,
        skip_interior,
        adaptive_ngram,
        trigram_draft,
        ngram_draft,
        cost_draft,
        dspark_width,
        draft_confidence,
        cumulative,
        max_draft_backoff,
    };
    #[cfg(feature = "teacher-bench")]
    if let Some(dir) = teacher_dir {
        return teacher::run(
            Path::new(&dir),
            &mut engine,
            drafter.as_mut(),
            &settings,
            &mut trace,
            &mut output,
        );
    }
    if mode == InputMode::Batch {
        let mut prefix = if reuse_prefix {
            super::prefix::Prefix::reserve(&engine, serving)
        } else {
            None
        };
        let stream = stream_tokenizer.is_some();
        let mut stdin = (!serving).then(|| batch_input(stream));
        #[cfg(feature = "deepseek-recipe")]
        let mut recipe_tokenizer = None;
        let mut index = 0;
        if stream {
            if let Some(worker) = session.as_deref_mut() {
                worker.send(Event::Ready {
                    ready: true,
                    context,
                });
            } else {
                writeln!(output, "{}", json!({"ready":true,"context":context}))?;
                output.flush()?;
            }
        }
        loop {
            let input = if let Some(worker) = session.as_deref_mut() {
                let Some((job, flag)) = worker.receive() else {
                    break;
                };
                BatchInput::Stream(job, flag)
            } else {
                let Some(input) = stdin.as_mut().unwrap().next() else {
                    break;
                };
                input?
            };
            index += 1;
            let mut emit = |output: &mut dyn Write, event: Event<'_>| -> io::Result<bool> {
                if let Some(worker) = session.as_deref_mut() {
                    worker.send(event);
                    return Ok(worker.stop_requested());
                } else if !matches!(event, Event::Progress { .. } | Event::PrefillProgress) {
                    serde_json::to_writer(&mut *output, &event)?;
                    writeln!(output)?;
                    output.flush()?;
                }
                Ok(false)
            };
            let mut prompt = bos_policy.start(bos);
            let mut request = GenerationSettings { ..settings };
            match input {
                BatchInput::Invalid => {
                    writeln!(output, "{}", json!({"error":"invalid_request"}))?;
                    output.flush()?;
                    continue;
                }
                BatchInput::Stream(job, cancelled) => {
                    engine.cancelled = cancelled;
                    if job
                        .logit_bias
                        .iter()
                        .any(|&(id, _)| id as usize >= super::VOCAB)
                    {
                        emit(
                            &mut output,
                            Event::Error {
                                error: "logit_bias token outside vocabulary",
                            },
                        )?;
                        continue;
                    }
                    if let Some(sampler) = engine.gpu.sampler.as_mut() {
                        sampler.set_bias(&job.logit_bias)?;
                    }
                    request.sampling = job.sampling;
                    let tokenizer = stream_tokenizer.as_ref().expect("stream tokenizer");
                    let legacy = |prompt: &mut Vec<u32>| {
                        tokenizer
                            .encode(job.prompt.as_str(), false)
                            .map(|e| prompt.extend_from_slice(e.get_ids()))
                    };
                    #[cfg(feature = "deepseek-recipe")]
                    let encoded = if let Some(ranges) = job.special_ranges.as_deref() {
                        use deepseek_recipe_encoding::{PromptTokenizer, TokenizerEncoder};
                        recipe_tokenizer
                            .get_or_insert_with(|| PromptTokenizer::new(tokenizer))
                            .encode_ids(&job.prompt, ranges)
                            .map(|ids| prompt.extend(ids))
                            .map_err(tokenizers::Error::from)
                    } else {
                        legacy(&mut prompt)
                    };
                    #[cfg(not(feature = "deepseek-recipe"))]
                    let encoded = legacy(&mut prompt);
                    match encoded {
                        Ok(()) if !prompt.is_empty() => {}
                        Err(e) if !serving => return Err(e),
                        _ => {
                            emit(
                                &mut output,
                                Event::Error {
                                    error: "invalid_prompt",
                                },
                            )?;
                            continue;
                        }
                    };
                    if job.count_only {
                        emit(
                            &mut output,
                            Event::InputTokens {
                                input_tokens: prompt.len(),
                            },
                        )?;
                        continue;
                    }
                    if prompt.len() >= context || job.max_tokens == 0 {
                        emit(
                            &mut output,
                            Event::Length {
                                error: "invalid_length",
                                prompt_tokens: prompt.len(),
                            },
                        )?;
                        continue;
                    }
                    let Ok(images) = super::vision::load(&prompt, &job.image_files) else {
                        emit(
                            &mut output,
                            Event::Error {
                                error: "invalid_images",
                            },
                        )?;
                        continue;
                    };
                    if let Some(cache) = prefix.as_mut() {
                        cache.restore(
                            &mut engine,
                            &prompt,
                            !images.is_empty(),
                            tokenizer.token_to_id("<｜User｜>"),
                            capacity,
                        )?;
                    } else {
                        engine.reset_sequence();
                    }
                    engine.images = images;
                    request.limit = limit.min(job.max_tokens).min(context - prompt.len());
                    emit(
                        &mut output,
                        Event::Prefill {
                            prefill: prompt.len(),
                            reused: engine.history.len(),
                        },
                    )?;
                }
                BatchInput::Ids(line) => {
                    let ids: Vec<u32> = serde_json::from_str(&line).map_err(|_| {
                        format!("expected a JSON array of token IDs on line {}", index)
                    })?;
                    engine.reset_sequence();
                    prompt.extend(ids);
                    if prompt.is_empty() {
                        return Err(format!(
                            "empty prompt after applying BOS policy on line {index}"
                        )
                        .into());
                    }
                }
            }
            if let Some(draft) = &mut drafter {
                draft.reset();
            }
            if let Some(trace) = &mut trace {
                trace.request = Some(index);
                trace.started = Instant::now();
            }
            let result = generate(
                &mut engine,
                drafter.as_mut(),
                GenerationInput {
                    prompt,
                    text: None,
                    tokenizer: stream_tokenizer.as_ref(),
                    stream: stream.then_some(&mut emit as &mut StreamFn),
                    prefix: prefix.as_mut(),
                },
                &request,
                &mut trace,
                &mut output,
            );
            if let Err(error) = result {
                if !engine.cancelled.load(Ordering::Relaxed)
                    || !error
                        .downcast_ref::<io::Error>()
                        .is_some_and(|e| e.kind() == io::ErrorKind::Interrupted)
                {
                    return Err(error);
                }
                // A partially evaluated chunk has inconsistent per-layer KV counts.
                if let Some(cache) = prefix.as_mut() {
                    cache.rollback(&mut engine)?;
                } else {
                    engine.reset_sequence();
                }
                if let Some(worker) = session.as_deref_mut() {
                    worker.send(Event::Cancelled {
                        finish_reason: "cancelled",
                    });
                } else {
                    writeln!(output, "{}", json!({"finish_reason":"cancelled"}))?;
                }
            }
            output.flush()?;
        }
    } else {
        generate(
            &mut engine,
            drafter.as_mut(),
            GenerationInput {
                prompt,
                text: input_text.as_deref().and_then(|text| text.to_str()),
                tokenizer: tokenizer.as_ref(),
                stream: None,
                prefix: None,
            },
            &settings,
            &mut trace,
            &mut output,
        )?;
    }
    if let (Some(path), Some(counts)) = (counts_output, engine.routing_counts.take()) {
        routing_profile::write(&model, Path::new(&path), counts)?;
    }
    Ok(())
}

enum BatchInput {
    Ids(String),
    Stream(StreamRequest, Arc<AtomicBool>),
    Invalid,
}

#[derive(serde::Deserialize)]
#[serde(untagged)]
enum StreamLine {
    Request(StreamRequest),
    Cancel { cancel: u64 },
}

// The client sends one job at a time. Keep reading while the GPU is busy so a
// cancel line can interrupt prefill even when no output has been produced.
fn batch_input(stream: bool) -> impl Iterator<Item = io::Result<BatchInput>> {
    let (tx, rx) = mpsc::sync_channel(1);
    std::thread::spawn(move || {
        let mut active = None;
        for line in io::stdin().lock().lines() {
            let input = match line {
                Err(e) => Err(e),
                Ok(line) if !stream => Ok(BatchInput::Ids(line)),
                Ok(line) => match parse_stream_line(&line, &mut active) {
                    Some(job) => Ok(job),
                    None => continue,
                },
            };
            if tx.send(input).is_err() {
                break;
            }
        }
    });
    rx.into_iter()
}

fn parse_stream_line(
    line: &str,
    active: &mut Option<(u64, Arc<AtomicBool>)>,
) -> Option<BatchInput> {
    match serde_json::from_str(line) {
        Ok(StreamLine::Request(job)) => {
            let cancelled = Arc::<AtomicBool>::default();
            *active = job.request_id.map(|id| (id, Arc::clone(&cancelled)));
            Some(BatchInput::Stream(job, cancelled))
        }
        Ok(StreamLine::Cancel { cancel }) => {
            if let Some((id, flag)) = active
                && *id == cancel
            {
                flag.store(true, Ordering::Relaxed);
            }
            None
        }
        Err(_) => Some(BatchInput::Invalid),
    }
}

#[test]
fn cancellation_only_targets_the_named_request() {
    let mut active = None;
    let mut submit = |line: &str| parse_stream_line(line, &mut active);
    let Some(BatchInput::Stream(_, first)) =
        submit(r#"{"request_id":3,"prompt":"a","max_tokens":4}"#)
    else {
        panic!()
    };
    assert!(submit(r#"{"cancel":4}"#).is_none());
    assert!(!first.load(Ordering::Relaxed));
    assert!(submit(r#"{"cancel":3}"#).is_none());
    assert!(first.load(Ordering::Relaxed));
    let Some(BatchInput::Stream(_, second)) =
        submit(r#"{"request_id":4,"prompt":"b","max_tokens":2}"#)
    else {
        panic!()
    };
    assert!(submit(r#"{"cancel":3}"#).is_none());
    assert!(!second.load(Ordering::Relaxed));
    assert!(matches!(
        submit(r#"{"prompt":"c","max_tokens":2}"#),
        Some(BatchInput::Stream(..))
    ));
}

struct GenerationSettings {
    sampling: crate::sampling::Sampling,
    capacity: usize,
    limit: usize,
    eos: u32,
    skip_interior: bool,
    adaptive_ngram: bool,
    trigram_draft: bool,
    ngram_draft: usize,
    cost_draft: bool,
    dspark_width: usize,
    draft_confidence: f32,
    cumulative: bool,
    max_draft_backoff: usize,
}

type StreamFn<'a> = dyn FnMut(&mut dyn Write, Event<'_>) -> io::Result<bool> + 'a;
struct GenerationInput<'a> {
    prefix: Option<&'a mut super::prefix::Prefix>,
    stream: Option<&'a mut StreamFn<'a>>,
    prompt: Vec<u32>,
    text: Option<&'a str>,
    tokenizer: Option<&'a Tokenizer>,
}

fn can_pair_chunks(capacity: usize, reserved: usize, current: usize, next: Option<usize>) -> bool {
    capacity >= 4096 && reserved == 2 * capacity && current == capacity && next == Some(capacity)
}

#[test]
fn layer_pairs_require_two_complete_chunks_and_reserved_space() {
    assert!(can_pair_chunks(16384, 32768, 16384, Some(16384)));
    assert!(!can_pair_chunks(16384, 16384, 16384, Some(16384)));
    assert!(!can_pair_chunks(8192, 16384, 8191, Some(8192)));
    assert!(!can_pair_chunks(8192, 16384, 8192, Some(8191)));
    assert!(!can_pair_chunks(8192, 16384, 8192, None));
}

fn generate(
    engine: &mut DeepSeek41<'_>,
    mut drafter: Option<&mut dspark::Drafter<'_>>,
    input: GenerationInput<'_>,
    settings: &GenerationSettings,
    trace: &mut Option<Trace>,
    mut output: impl Write,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let GenerationInput {
        mut prefix,
        mut stream,
        prompt,
        text,
        tokenizer,
    } = input;
    let GenerationSettings {
        sampling,
        capacity,
        limit,
        eos,
        skip_interior,
        adaptive_ngram,
        trigram_draft,
        ngram_draft,
        cost_draft,
        dspark_width,
        draft_confidence,
        cumulative,
        max_draft_backoff,
    } = *settings;
    engine.gpu.start_sampling(sampling, &prompt)?;
    engine.gpu.gemm_calls = 0;
    engine.gpu.gemm_trials = 0;
    engine.gpu.cpu_routes = 0;
    engine.upper_rows_skipped = 0;
    if prompt.len() > engine.context {
        return Err(format!("input exceeds the {}-token context", engine.context).into());
    }
    engine.gpu.predictions = 0;
    let tier_before = engine.gpu.iq_stats();
    let skipped_before = engine.skipped_disk_routes;
    let reused = engine.history.len();
    engine.validate_tokens(&prompt[reused..])?;
    let prompt_tokens = prompt.len();
    let limit = limit.min(engine.context + 1 - prompt_tokens);
    if let Some(trace) = trace.as_ref().filter(|trace| trace.content) {
        trace.emit("input", json!({"text": text, "token_ids": prompt}))?;
    }
    #[cfg(feature = "hip")]
    engine.gpu.set_route_decode(false);
    let monitor_io = trace.is_some() || engine.expert_io.is_some();
    engine.gpu.read_wait_ns = monitor_io.then_some(0);
    let prefill_read_bytes = monitor_io.then(process_read_bytes).flatten();
    if let Some(trace) = trace.as_mut() {
        trace.read_bytes = prefill_read_bytes;
    }
    if let Some(io) = &mut engine.expert_io {
        io.reset();
    }
    let split = prefix
        .as_ref()
        .map_or(reused, |p| p.split(reused, prompt_tokens));
    let (preceding, final_chunk) = super::prefix::prefill_parts(&prompt, split, capacity);
    let mut prefill_ns = 0;
    {
        let mut chunks = prompt[reused..split]
            .rchunks(capacity)
            .rev()
            .chain(preceding)
            .peekable();
        while let Some(chunk) = chunks.next() {
            let started = trace.as_ref().map(|_| Instant::now());
            // Preserve a complete system snapshot. The last intermediate
            // snapshot can omit the upper rings if the tail replaces them.
            // A checkpoint may be taken after the pair but never between
            // these two interior chunks. The following chunk must rebuild
            // the upper layers on its own.
            let mut chunk = chunk;
            if skip_interior
                && engine.history.len() >= split
                && can_pair_chunks(
                    capacity,
                    engine.prefill_capacity(),
                    chunk.len(),
                    chunks.peek().map(|c| c.len()),
                )
                && engine.rebuilds_upper(2 * capacity)
                && engine.rebuilds_upper(chunks.clone().nth(1).unwrap_or(final_chunk).len())
            {
                chunks.next();
                let first = engine.history.len();
                chunk = &prompt[first..first + 2 * capacity];
            }
            let next = chunks.peek().copied();
            let interior = skip_interior
                && engine.history.len() >= split
                && engine.prefill_interior(chunk, next.unwrap_or(final_chunk).len())?;
            if !interior {
                engine.prefill_chunk(chunk, false)?;
            }
            if let Some(emit) = stream.as_mut() {
                emit(&mut output, Event::PrefillProgress)?;
            }
            if (!interior || next.is_none())
                && let Some(cache) = prefix.as_mut()
            {
                cache.save(engine, prompt_tokens, capacity, interior)?;
            }
            if let (Some(trace), Some(started)) = (trace.as_mut(), started) {
                let last = engine.history.len() - 1;
                prefill_ns += trace.step(engine, started, (last, chunk.len()), "prefill", false)?;
            }
        }
    }
    let started = trace.as_ref().map(|_| Instant::now());
    let mut token = engine.prefill_chunk_pick(final_chunk)?;
    #[cfg(feature = "hip")]
    engine.gpu.set_route_decode(true);
    if final_chunk.len() > super::SLIDING_WINDOW
        && let Some(cache) = prefix.as_mut()
    {
        cache.save(engine, prompt_tokens, capacity, false)?;
    }
    let mut first_token_ns = None;
    if let (Some(trace), Some(started)) = (trace.as_mut(), started) {
        if token != eos {
            first_token_ns = Some(trace.started.elapsed().as_nanos() as u64);
        }
        prefill_ns += trace.step(
            engine,
            started,
            (prompt.len() - 1, final_chunk.len()),
            "prefill",
            true,
        )?;
    }
    let mut generated = Vec::with_capacity(limit);
    let mut decode_ns = 0;
    let mut drafted = 0;
    let mut accepted = 0;
    engine.batch_verifications = 0;
    let mut acceptance = Acceptance::default();
    let mut trigram = (trigram_draft && ngram_draft > 0).then(trigram::Trigram::new);
    let mut ngram_drafted = 0;
    let mut ngram_accepted = 0;
    let mut dspark_attempts = 0;
    let mut dspark_empty_attempts = 0;
    let mut dspark_rejected_attempts = 0;
    let mut dspark_skipped = 0;
    let mut dspark_delay = 0;
    let mut next_dspark = 0;
    let mut dspark_ns = 0;
    let mut costs = draft_cost::Controller::new(dspark_width);
    let mut dspark_by_width = [DraftTiming::default(); dspark::BLOCK + 1];
    let mut dspark_commit_ns = 0;
    let mut verification_ns = 0;
    let mut verification_rounds = 0;
    let prefill_wait = engine.gpu.read_wait_ns;
    let decode_read_bytes = monitor_io.then(process_read_bytes).flatten();
    let prefill_storage_bytes = decode_read_bytes
        .zip(prefill_read_bytes)
        .and_then(|(after, before)| after.checked_sub(before));
    if let Some(io) = &mut engine.expert_io {
        io.report("prefill", prefill_wait, prefill_storage_bytes);
    }
    engine.gpu.read_wait_ns = prefill_wait.map(|_| 0);
    let mut decoder = tokenizer
        .filter(|_| stream.is_some())
        .map(|t| t.decode_stream(true));
    let mut produced = 0;
    let mut send = |ids: &[u32]| -> Result<bool, Box<dyn std::error::Error + Send + Sync>> {
        if let Some(decoder) = &mut decoder {
            produced += ids.len();
            stream.as_mut().unwrap()(&mut output, Event::Progress { tokens: produced })?;
            for &id in ids {
                if let Some(delta) = decoder.step(id)? {
                    if stream.as_mut().unwrap()(&mut output, Event::Delta { delta: &delta })? {
                        return Ok(true);
                    }
                }
            }
        }
        Ok(false)
    };
    let mut stopped = false;
    if token != eos {
        generated.push(token);
        stopped = send(&generated)?;
    }
    let mut lookup = if ngram_draft != 0 { prompt } else { Vec::new() };
    if ngram_draft != 0 {
        lookup.push(token);
    }
    while !stopped && token != eos && generated.len() < limit {
        let started = trace.as_ref().map(|_| Instant::now());
        let position = engine.history.len();
        let remaining = limit - generated.len() - 1;
        let max = remaining.min(ngram_draft);
        let proposal = match &mut trigram {
            Some(index) => index.lookup(&lookup, max, eos),
            None => lookup_draft(&lookup, max, eos),
        };
        let repeated = if let Some(index) = &trigram {
            &proposal[..index.width(proposal.len())]
        } else if adaptive_ngram {
            &proposal[..acceptance.width(proposal.len())]
        } else {
            proposal
        };
        let from_ngram = !repeated.is_empty();
        let wants_dspark = !from_ngram && remaining != 0 && drafter.is_some();
        let from_dspark = wants_dspark && position >= next_dspark;
        dspark_skipped += usize::from(wants_dspark && !from_dspark);
        let measured = (from_dspark && cost_draft && remaining >= dspark_width).then(Instant::now);
        let width = if measured.is_some() {
            costs.width()
        } else {
            remaining.min(dspark_width)
        };
        let mut proposed = Vec::new();
        let candidates: &[u32] = if let Some(draft) = drafter.as_mut().filter(|_| from_dspark) {
            let started = monitor_io.then(Instant::now);
            dspark_attempts += 1;
            draft.commit_target(engine)?;
            dspark_commit_ns += started.map_or(0, |time| time.elapsed().as_nanos() as u64);
            proposed.extend(
                draft
                    .propose(engine, token, width, draft_confidence, cumulative)?
                    .iter()
                    .map(|candidate| candidate.token)
                    .take_while(|&id| id != eos),
            );
            if let Some(start) = started {
                let elapsed = start.elapsed().as_nanos() as u64;
                dspark_ns += elapsed;
                dspark_by_width[proposed.len()].draft_ns += elapsed;
            }
            &proposed
        } else {
            repeated
        };
        let target_start =
            (monitor_io && (from_dspark || !candidates.is_empty())).then(Instant::now);
        let (tokens, count, phase, accepted_now) = if candidates.is_empty() {
            (vec![engine.forward_pick(token)?], 1, "decode", 0)
        } else {
            let draft = engine.verify_target(token, candidates, from_dspark)?;
            verification_rounds += 1;
            drafted += candidates.len();
            accepted += draft.accepted;
            if from_ngram {
                if adaptive_ngram {
                    acceptance.observe(candidates.len(), draft.accepted);
                }
                ngram_drafted += candidates.len();
                ngram_accepted += draft.accepted;
            }
            (draft.tokens, candidates.len() + 1, "verify", draft.accepted)
        };
        if let Some(t) = measured {
            costs.record(width, t.elapsed().as_secs_f64(), tokens.len());
        }
        if let Some(start) = target_start {
            let elapsed = start.elapsed().as_nanos() as u64;
            if !candidates.is_empty() {
                verification_ns += elapsed;
            }
            if from_dspark {
                let timing = &mut dspark_by_width[candidates.len()];
                timing.rounds += 1;
                timing.accepted += accepted_now;
                timing.target_ns += elapsed;
            }
        }
        if from_dspark {
            dspark_empty_attempts += usize::from(candidates.is_empty());
            dspark_rejected_attempts += usize::from(!candidates.is_empty() && accepted_now == 0);
            dspark_delay = if accepted_now == 0 {
                (2 * dspark_delay).max(1).min(max_draft_backoff)
            } else {
                0
            };
            next_dspark = engine.history.len() + dspark_delay;
        }
        if let Some(index) = &mut trigram {
            index.observe(proposal, &tokens);
        }
        token = *tokens.last().expect("target token");
        if ngram_draft != 0 {
            lookup.extend_from_slice(&tokens);
        }
        let start = generated.len();
        generated.extend(tokens.into_iter().take_while(|&token| token != eos));
        stopped = send(&generated[start..])?;
        if let (Some(trace), Some(started)) = (trace.as_mut(), started) {
            decode_ns += trace.step(engine, started, (position, count), phase, true)?;
        }
    }
    let decode_storage_bytes =
        decode_read_bytes.and_then(|before| process_read_bytes()?.checked_sub(before));
    if let Some(io) = &mut engine.expert_io {
        io.report("decode", engine.gpu.read_wait_ns, decode_storage_bytes);
        if dspark_attempts != 0 {
            eprintln!(
                "{}",
                json!({"event": "draft_cost", "by_width": dspark_by_width})
            );
        }
    }
    let output_text = tokenizer
        .filter(|_| stream.is_none() || trace.as_ref().is_some_and(|t| t.content))
        .map(|tokenizer| tokenizer.decode(&generated, true))
        .transpose()?;
    if let Some(send) = stream {
        send(
            &mut output,
            Event::Finish {
                finish_reason: if token == eos { "stop" } else { "length" },
                prompt_tokens,
                completion_tokens: generated.len(),
            },
        )?;
    } else {
        match &output_text {
            Some(text) => writeln!(output, "{text}")?,
            None => writeln!(output, "{generated:?}")?,
        }
    }
    if let Some(trace) = trace {
        if trace.content {
            trace.emit(
                "output",
                json!({ "text": output_text, "token_ids": generated }),
            )?;
        }
        let mut summary = json!({
            "predicted_expert_reads": engine.gpu.predictions,
            "iq_base_uses": engine.gpu.iq_stats()[0] - tier_before[0],
            "iq_upgrades": engine.gpu.iq_stats()[1] - tier_before[1],
            "iq_refinement_bytes": engine.gpu.iq_stats()[2] - tier_before[2],
            "first_token_ns": first_token_ns,
            "prefill_ns": prefill_ns,
            "decode_ns": decode_ns,
            "generated_tokens": generated.len(),
            "skipped_disk_routes": engine.skipped_disk_routes - skipped_before,
            "drafted_tokens": drafted,
            "accepted_draft_tokens": accepted,
            "ngram_drafted_tokens": ngram_drafted,
            "ngram_accepted_tokens": ngram_accepted,
            "dspark_routes_skipped": drafter.as_ref().map_or(0,|d| d.skipped_routes), "dspark_attempts": dspark_attempts,
            "dspark_empty_attempts": dspark_empty_attempts,
            "dspark_rejected_attempts": dspark_rejected_attempts,
            "dspark_skipped": dspark_skipped,
            "dspark_ns": dspark_ns,
            "dspark_output_pairs": drafter.as_ref().map_or(0, |draft| draft.output_pairs),
            "dspark_host_markov_rows": drafter.as_ref().map_or(0, |draft| draft.host_markov_rows),
            "dspark_draft_attention_pairs": drafter.as_ref().map_or(0, |draft| draft.attention_pairs()),
            "dspark_commit_ns": dspark_commit_ns,
            "dspark_context_rows_skipped": drafter.as_ref().map_or(0, |draft| draft.skipped_context_rows),
            "verification_ns": verification_ns,
            "gemm_calls":engine.gpu.gemm_calls,"gemm_trials":engine.gpu.gemm_trials,"cpu_routes":engine.gpu.cpu_routes, "verification_rounds": verification_rounds, "batch_verifications":engine.batch_verifications,"upper_rows_skipped":engine.upper_rows_skipped,
            "verification_output_pairs": engine.verification_output_pairs,
            "prefill_expert_wait_ns": prefill_wait,
            "decode_expert_wait_ns": engine.gpu.read_wait_ns,
            "prefill_storage_read_bytes": prefill_storage_bytes,
            "decode_storage_read_bytes": decode_storage_bytes,
            "finish_reason": if token == eos { "eos" } else { "limit" },
        });
        if trace.request.is_some() {
            summary["prompt_tokens"] = json!(prompt_tokens);
            summary["output_limit"] = json!(limit);
        }
        if drafter.is_some() {
            if cost_draft {
                summary["draft_width_counts"] = json!(costs.rounds);
            }
            summary["dspark_by_width"] = json!(dspark_by_width);
        }
        trace.emit("summary", summary)?;
    }
    Ok(())
}

fn lookup_draft(history: &[u32], max: usize, eos: u32) -> &[u32] {
    if max == 0 {
        return &[];
    }
    for n in (2..=8.min(history.len().saturating_sub(1))).rev() {
        let suffix = &history[history.len() - n..];
        if let Some(i) = history[..history.len() - 1]
            .windows(n)
            .rposition(|window| window == suffix)
        {
            let next = &history[i + n..];
            let width = next.iter().take(max).take_while(|&&id| id != eos).count();
            return &next[..width];
        }
    }
    &[]
}

// A rejected token censors all subsequent observations in its window.
#[derive(Default)]
struct Acceptance {
    counts: [(u32, u32); 8],
    matches: u32,
}
impl Acceptance {
    fn width(&mut self, max: usize) -> usize {
        if max == 0 {
            return 0;
        }
        self.matches += 1;
        if self.matches.is_multiple_of(16) {
            return max;
        }
        let mut joint = 1.;
        for (i, &(hits, total)) in self.counts[..max].iter().enumerate() {
            joint *= (hits + 9) as f32 / (total + 10) as f32;
            if joint < if i == 0 { 0.75 } else { 0.5 } {
                return i;
            }
        }
        max
    }
    fn observe(&mut self, width: usize, accepted: usize) {
        for (i, (hits, total)) in self.counts[..width.min(accepted + 1)]
            .iter_mut()
            .enumerate()
        {
            *hits += u32::from(i < accepted);
            *total += 1;
            if *total >= 64 {
                *hits /= 2;
                *total /= 2;
            }
        }
    }
}
#[cfg(test)]
mod tests {
    #[test]
    fn compact_experts_do_not_end_option_parsing() {
        let args = [
            "missing.gguf",
            "1",
            "--resident-experts-only",
            "--compact-cold-experts",
            "--warm-expert-cache",
            "--expert-mode",
            "invalid",
        ];
        let error = super::run(
            args.into_iter().map(std::ffi::OsString::from),
            super::InputMode::TokenIds,
            std::io::sink(),
        )
        .unwrap_err();
        assert!(error.to_string().contains("--expert-mode requires"));
    }

    #[test]
    fn adaptive_width_probes_after_rejections() {
        let mut a = super::Acceptance::default();
        for _ in 0..8 {
            a.observe(5, 1);
        }
        assert_eq!(a.width(5), 1);
        assert_eq!(a.counts[2], (0, 0));
        for _ in 0..8 {
            a.observe(5, 0);
        }
        assert_eq!(a.width(5), 0);
        for _ in 0..13 {
            a.width(5);
        }
        assert_eq!(a.width(5), 5);
    }

    use super::lookup_draft;

    #[test]
    fn draft_uses_longest_recent_suffix_and_stops_before_eos() {
        let history = [7, 1, 2, 3, 0, 8, 1, 2, 4, 7, 1, 2];
        assert_eq!(lookup_draft(&history, 4, 0), [3]);
        assert!(lookup_draft(&history[..9], 4, 0).is_empty());
        assert!(lookup_draft(&history, 0, 0).is_empty());
        assert_eq!(lookup_draft(&[1, 2, 3, 4, 1, 2], 1, 0), [3]);
        assert_eq!(lookup_draft(&[1, 2, 3, 1, 2, 4, 1, 2], 1, 0), [4]);
    }
}

fn token_id(model: &Gguf, key: &str) -> Result<u32, Box<dyn std::error::Error + Send + Sync>> {
    Ok(model
        .metadata
        .get(key)
        .and_then(Value::as_u64)
        .ok_or_else(|| format!("missing GGUF {key}"))?
        .try_into()?)
}
