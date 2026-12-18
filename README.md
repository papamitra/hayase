# Hayase

[日本語](README_ja.md) · [Changelog](CHANGELOG.md)

Hayase is an experimental LLM inference engine written in Rust for Linux on amd64 (x86_64) and aarch64.

**Supported model** — DeepSeek V4.1 Flash 1214 in [`UD-IQ2_XXS`](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/tree/main/UD-IQ2_XXS) GGUF format and [`UD-IQ1_M`](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/tree/main/UD-IQ1_M) on GB10. Other quantizations may not work.

Hayase draws on [Abyss](https://github.com/zephel01/Abyss) and [Strata-DS](https://github.com/Jackwwg83/Strata-DS) for inference design and performance optimizations.

## Test systems

We tested the 1214 checkpoint with UD-IQ2_XXS on R9700 and UD-IQ1_M on GB10.

| Hardware | OS | Memory | Storage | Backend |
|---|---|---|---|---|
| AMD Ryzen 5 7500F + Radeon AI PRO R9700 | Ubuntu 26.04.1 LTS (x86_64) | 128 GB RAM + 32 GB VRAM | 2 NVMe SSDs | HIP (`gfx1201`) |
| NVIDIA GB10 | Ubuntu 24.04.5 LTS (aarch64) | 128 GB unified memory | 1 NVMe SSD | CUDA 13.0 (`sm_121`) |

## GB10 performance

We measured DeepSeek V4.1 Flash 1214 [UD-IQ1_M](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/tree/main/UD-IQ1_M) on one GB10 using the [default settings](configs/gb10.toml) with refusal suppression disabled.

| First prefill | Time to first delta | Streaming | Including waits | Mean KL |
|---:|---:|---:|---:|---:|
| 270.9 tok/s | 15.10 s | **25.43 tok/s** | 17.87 tok/s | 0.1522 nats |

**Speed.** One synthetic chat and coding session ran without warm-up. Prefill covers the first 4,090-token prompt. Streaming covers 1,920 output tokens across six turns with KV reuse, timed from the first reasoning or answer delta to the end of each stream. The wait-inclusive rate also counts the time to the first delta on every turn. Both rates exclude model loading. See [benchmark conditions and reproduction steps](BENCHMARK.md).

**Accuracy.** A separate test measured KL divergence from [Anemone’s 1214 reference distribution](https://huggingface.co/datasets/anoane/anemone-ds41f1214-golden) to Hayase. We compared full-vocabulary probabilities at the first 128 teacher-forced positions in each of four cases covering coding, math, prose and summarization. Top-1 agreement was 466/512 (91.02%). These cases do not measure long-context accuracy.

## Build

With Rust, Cargo, and the GPU toolkit installed, run the command for your GPU from the repository root. GPU builds require the hipCUB headers from ROCm or CUB from CUDA.

```sh
# R9700 with ROCm 10.1.0
cargo build --locked --release --features hip --target-dir target

# GB10 with CUDA 13
cargo build --locked --release --features cuda --target-dir target
```

The HIP executable defaults to `HSA_ENABLE_MWAITX=0` to reduce CPU wait latency on AMD processors. This can increase power use. Set `HSA_ENABLE_MWAITX=1` before launching Hayase to restore ROCr's power-saving behavior.

## OpenAI-compatible chat API

Enable the optional `server` feature to build `hayase-server`. On GB10, set `first_shard`, `tokenizer`, `profile` and `draft` to the first model shard, official `tokenizer.json`, expert placement profile and DSpark checkpoint. Use a trusted local template for the same model.

```sh
cargo build --locked --release --features cuda,server --bin hayase-server --target-dir target
export HAYASE_MODEL_ID=hayase-deepseek-v4.1-flash-1214
export HAYASE_CHAT_TEMPLATE=/path/to/chat_template.jinja
export HAYASE_API_KEY="$(openssl rand -hex 32)"
./target/release/hayase-server --config configs/gb10.toml \
  --model "$first_shard" --stream-json "$tokenizer" \
  --expert-profile "$profile" --dspark "$draft"
```

### R9700 startup placement

Default and Fast include the [Strata-DS ranking](src/models/deepseek41/strata/README.md). On R9700, omit `--expert-profile "$profile"` from the example above or pass `--expert-profile builtin:strata-ds`. An explicit local JSON profile takes precedence and uses the previous placement policy. GB10 and R9700 Quality defaults are unchanged.

Use the [offline profile tools](tools/expert-profile/README.md) to collect routing frequencies by domain and export your own STRP v1 file. Pass its path with `--expert-profile` for global placement.

R9700 Default proposes up to three DSpark tokens. With `speculative.dspark_cumulative = true`, it stops before the first candidate that brings the product of confidence scores below `dspark_confidence` (0.35). The product resets for each proposal. To restore per-token filtering, use `--no-dspark-cumulative --dspark-confidence 0.55`.

To apply an additional verification filter, pass `--dspark-cold-map FILE` or set `paths.dspark_cold_map`. Supply a local JSON array of 40 rows in layer order, each containing zero or more distinct expert IDs (0–383). The [profile tools](tools/expert-profile/README.md) can apply one frequency threshold across all layers. After normal tail pruning, DSpark verification also skips listed SSD-only routes ranked second or lower. This can change output. The map is optional and not bundled. It cannot be combined with `--dspark-skip-from` or `--dspark-cold-count`.

Hayase fills VRAM in global rank order, then fills RAM from the remaining experts. Every VRAM expert can be replaced. If the ranked allocation would leave a layer without a slot, Hayase falls back to the previous per-layer allocation. The bundled table contains ranks only. Layer lookahead and adaptive IQ require a JSON profile with measured counts.

### Import a local expert frequency table

For DeepSeek V4.1 Flash, supply a local table for the same model revision and expert numbering. Each row contains a layer ID (0–39) and 384 unsigned 32-bit hit counts in expert ID order, separated by whitespace. Hayase does not bundle or download hit counts.

```sh
./target/release/hayase --ds41-import-counts "$first_shard" /path/to/expert_counts.txt ./routing.local.json
```

The importer creates a new profile for the target GGUF layout. Pass `--expert-profile ./routing.local.json` to rank experts for VRAM and RAM placement. Repeat the conversion for a different layout. The counts alone cannot identify the source model.

For experimental DSpark verification with Q8 expert mode, add both `--dspark-skip-from 4 --dspark-cold-count 64` (TOML keys `speculative.dspark_skip_from` and `speculative.dspark_cold_count`). These are example values. During DSpark verification this replaces the preset's route pruning. A route is skipped only if its one-based router rank is 4 or worse, its expert is among the 64 least used in that layer, and it is absent from both VRAM and RAM. Larger expert IDs are considered colder on ties. Valid ranges are 1–6 and 1–383. This can change output and increase SSD traffic. Omit both flags to retain the preset's policy.

### Presets

| Use | R9700 | GB10 | DSpark |
|---|---|---|---|
| Default, long prompts | [r9700.toml](configs/r9700.toml) | [gb10.toml](configs/gb10.toml) | Required |
| Accuracy baseline | [r9700-quality.toml](configs/r9700-quality.toml) | [gb10-quality.toml](configs/gb10-quality.toml) | Optional |
| Approximate prefill and decode | [r9700-fast.toml](configs/r9700-fast.toml) | [gb10-fast.toml](configs/gb10-fast.toml) | Required |

GB10 Default keeps all six expert routes during prefill in 4,096-token chunks. It uses at most five routed experts during decode and verification and checks up to five DSpark proposals. Both Quality presets disable expert pruning while retaining weight quantization and Q8 arithmetic.

The default inherits quality, and fast inherits the default. `--config auto` selects the default for the compiled backend. Configured runs default to a 262,144-token context and a 16,384-token output limit capped by the context. See [local.toml.example](configs/local.toml.example) for overrides and inspect resolved settings with `hayase --config configs/local.toml --print-config`.

GB10 Default enables `--io-uring` to use registered buffers for on-demand expert reads during decoding and draft verification. Parallel prompt reads use separate spare buffers when available. This option requires direct expert reads, kernel support for io_uring and sufficient locked memory. If registration fails at startup, pass `--no-io-uring`.

To render DeepSeek V4.1 prompts with the official [deepseek-recipe](https://github.com/deepseek-ai/deepseek-recipe), build with `cuda,deepseek-recipe` or `hip,deepseek-recipe` and set `HAYASE_CHAT_BACKEND=recipe`. No Jinja file is needed. With this build, leaving the backend unset selects Jinja when `HAYASE_CHAT_TEMPLATE` is present and Recipe otherwise. Recipe treats literal special-token spellings in message text as ordinary text, which can change input IDs. Hayase still runs inference and parses the output.

For R9700 use `hip,server` and `configs/r9700.toml`. Add `--expert-mirror` for a second SSD. The HTTP listener defaults to `127.0.0.1:8091`. Override it with `HAYASE_BIND`. Set `HAYASE_MODEL_ID` as shown above to advertise 1214. Use a TLS proxy for remote access.

Set `HAYASE_MODEL_ALIAS` to accept one previous model ID in chat requests. Both responses and `/v1/models` report only the active ID.

Set `HAYASE_ALLOWED_IPS` to a comma-separated list of client IP addresses to restrict all endpoints, including health checks. Without it, the listener accepts any peer. Under systemd, `Type=notify` waits for model readiness. The health response includes `context` and `busy` (running or queued work).

- Check readiness with `GET /health`. Both `GET /v1/models` and `POST /v1/chat/completions` require `Authorization: Bearer <value of HAYASE_API_KEY>`.
- One request runs at a time with room for two waiting requests. Waiting longer than 30 seconds for a worker returns HTTP 429. The server caps `max_tokens` or `max_completion_tokens` at the configured limit and remaining context. Set `stream: true` for SSE. Disconnecting cancels inference.
- Thinking is on by default. Omit `reasoning_effort` or set it to `null` or `"auto"` to use the chat template’s default effort. For direct answers set it to `"none"` or set `chat_template_kwargs.enable_thinking` to `false`.
- Explicit effort levels are `low`, `medium`, `high`, `max` (50, 62, 75, 100) or an integer from 1 to 100. The server returns reasoning in `reasoning_content` and the answer in `content`. Function tools support `auto` and `none` for `tool_choice`.
- Text requests in one process reuse identical token prefixes across sessions. The server keeps one checkpoint for system instructions and tool definitions before the first user turn, rounded down to a multiple of 128 tokens. See `usage.prompt_tokens_details.cached_tokens`. For SSE enable `stream_options.include_usage`. Pass `--no-reuse-prefix` to avoid sharing cached prefixes between users or to enable tracing.
- Images require an external SVE1 encoder. Set `HAYASE_VISION_ENCODER`, `HAYASE_MMPROJ` and `HAYASE_VISION_MODEL` to the executable, projection weights and the same first model shard. Use Base64 JPEG, PNG or WebP data URLs in `image_url.url`. Limits are 24 MiB per body, 10 MiB per image and 16 images.

### Initial BOS token

```toml
[engine]
bos_policy = "model"  # model / space / omit
```

The server and CLI use the GGUF beginning-of-sequence token by default. To experiment with short prompts on Flash 1214, use `space` to replace it with one standalone ASCII space token or `omit` to add nothing. Results depend on the prompt. The CLI override is `--bos-policy space`. Explicit input IDs are preserved, and teacher benchmarks always use their original IDs.

### Sampling

Set the server default with `HAYASE_SAMPLING_MODE`. A top-level request field such as `"sampling_mode": "custom"` overrides it for one request. The CLI and benchmarks remain greedy.

| Mode | Token selection |
|---|---|
| `custom` (API default) | Explicit client values take precedence even during thinking. Omitted temperature and top_p follow Recipe defaults, both 1.0 for V4.1 Flash. Jinja uses the same defaults. |
| `recipe` | Requires the Recipe backend. Thinking fixes temperature at 1.0 and floors top_p at 0.95. With thinking off, temperature follows the request and top_p is 1.0. Custom-only controls are ignored. |
| `greedy` | Always selects the highest score and ignores sampling fields. This restores the previous behavior. |

Example fields for a client such as SillyTavern

```json
{"temperature": 0.8, "top_p": 0.95, "top_k": 40, "min_p": 0.02, "seed": 42}
```

- `temperature` ranges from 0 to 2 and `top_p` must be positive and at most 1. In custom mode, temperature zero selects the maximum after penalties. `seed` accepts integers from 0 through 2⁶³−1. Omit it or send −1 in custom mode for a fresh random seed. Approximate computation and cache state can change outputs even with a fixed seed.
- Custom mode applies `repetition_penalty` (0.01–100, default 1) to tokens seen in the prompt or completion. It subtracts `frequency_penalty` per generated occurrence and `presence_penalty` once for any generated occurrence (both −2 to 2, default 0). Counts reset for every request.
- The GPU filters by `top_k` (0 or −1 disables it), `min_p` relative to the highest probability (0–1), then cumulative `top_p` before drawing. Both top_k and min_p are custom-only and default to 0. DSpark accepts proposals only while they match target draws. Sampling can reduce acceptance and throughput.

## Optional disk expert pruning

With a routed Q8 cache, `--disk-keep 3 --disk-skip-below 0.15` protects the top three routes and any route carrying at least 15% of the normalized weight. Hayase skips an uncached expert only if all uses in the current batch fall below both thresholds. Shared experts and cached experts are retained. The remaining weights keep their original scale.

Without a preset, CUDA keeps all six routes by default. HIP defaults to `--tail-skip-w 0.02` with cached Q8. Use `--tail-skip-w 0` to disable that threshold. Using `--disk-keep 2` alone protects only the top two ranks on cache misses. This approximation applies to prompt processing, decoding and target verification. Outputs can vary with cache contents and batch boundaries. It cannot be combined with `--max-cold-share`. In TOML, use `disk_keep` and `disk_skip_below` under `[engine]`. The `--timing` summary counts skipped uses in `skipped_disk_routes`, including rejected verification positions.

With both policies enabled, `--ssd-tail-keep` (including its optional `--ssd-skip-coverage-pct` threshold) takes precedence for single-token batches and speculative verification. Multi-token prompt batches continue to use `--disk-keep` and `--disk-skip-below`.

`configs/gb10-fast.toml` opts into approximate decoding with DSpark. Supply the model, expert profile and draft checkpoint paths. During decoding and verification, Hayase keeps all cached routes. If they cover at least 15% of the six routed weights at a position, it skips every disk-only route there. Otherwise it also protects any expert ranked first anywhere in the verification window. The shared expert is always computed. The 15% threshold does **not** cap the discarded weight.

To protect the top two routes during GB10 prefill, use `--config configs/gb10-fast.toml --disk-keep 2 --disk-skip-below 0.20`. Multi-token prompt batches keep all cached routes. Hayase reads an uncached expert if any position ranks it first or second or gives it at least 20% of the routed weight. This approximation can change generated text. Decoding and draft verification retain the routing rules of `gb10-fast.toml`. To cap prefill at four routes, use `--config configs/gb10-fast.toml --prefill-experts 4`.

## Expert cache and experimental inference options

The R9700 default (`configs/r9700.toml`) enables `--skip-interior` without moving chunk boundaries. A prompt that fits in one chunk cannot benefit from this skip. During decode and verification, eligible local experts covering at least 60% of the routed weight allow all disk reads for that position to be skipped. Below that threshold, disk-only experts through rank two are eligible. Batched verification can share experts across positions.

The R9700 default enables route history. Use `--no-route-history` or set `route_history = false` under `[cache]` to restore the 0.3.1 eviction policy. The other options below are off in all presets except for `--skip-interior` in the two default presets. Cache-dependent pruning and batched verification can change outputs when cache contents or batch boundaries change.

| CLI | TOML key | Behavior |
| --- | --- | --- |
| `--skip-interior` | `engine.skip_interior` | With `--prompt-skip`, stop eligible intermediate text chunks after storing layer 20 KV and index keys. System checkpoints stay complete. An edit can reuse a partial checkpoint only when its next batch rebuilds all missing upper layers. Short edits that cross that checkpoint may need a longer replay. Approximate decode can change as different experts stay cached. |
| `--rebuild-upper-cache` | `engine.rebuild_upper_cache` | Requires `--prompt-skip`. When a later text chunk replaces the upper KV state, clear dynamic expert slots and routing history from layer 20 onward. Pinned weights stay resident. Enable on both sides when comparing `--skip-interior` on and off. This can increase SSD reads and change approximate decode. Off by default. |
| `--layer-lookahead` | `io.layer_lookahead` | Predict missing experts before attention using the expert profile and recent prompt batches. Requires GPU residuals. Use HIP with io_uring, expert read ahead and chunks ≥2048, or CUDA with parallel direct reads, no io_uring and chunks ≥512. Incorrect predictions can increase I/O. |
| `--route-history` | `cache.route_history` | Use recent routing weights to choose eviction victims in the routed cache. History lasts for the engine lifetime. |
| `--cost-draft` | `speculative.cost_draft` | Adjust the DSpark proposal cap per request using measured time per committed token. Requires a draft checkpoint. |
| `--compact-q4` | `gpu.compact_q4` | CUDA only. At startup, allocate about 2.8 GiB with DSpark for 4-bit copies of resident Q6_K attention projections and the proposal head. Use them for batches of 1–6 positions. The target output head retains its original weights. Requires Q8_1 attention. Enabled in GB10 Default. |
| `--decode-experts N` | `engine.decode_experts` | Cap the remaining routed experts per position after `--ssd-tail-keep` filtering, keeping the largest contributions without rescaling. Applies to single-token steps and speculative verification. GB10 Default uses 5. A cap of 6 leaves routes unchanged. Smaller values require `--ssd-tail-keep` and can reduce accuracy. |
| `--dspark-gumbel` | `speculative.dspark_gumbel` | DSpark servers only. Share random draws between the draft and target at temperature 1 with no filtering or penalties. Enabled in R9700 and GB10 Default. |
| `--wide-iq-gate` | `gpu.wide_iq_gate` | On R9700 with `--wmma-experts`, use WMMA for fused IQ2_XXS and IQ1_S gate/up batches above 128 positions. This changes rounding and may change generated tokens. |
| `--iq-reuse` | `gpu.iq_reuse` | Reuse packed weights across short groups of rows on HIP. |
| `--cluster-index` | `engine.cluster_index` | Approximate upper-layer attention by probing 1,024 blocks instead of 2,048 beyond 24,576 positions on HIP or 16,384 on CUDA. |
| `--adaptive-iq-mib 512` | `cache.adaptive_iq_mib` | Set a RAM budget in MiB for signs, scales and scratch for selected disk-only IQ experts. Requires an expert profile and a writable `TMPDIR` supporting anonymous temporary files (`O_TMPFILE`). Allow up to twice the budget for temporary refinement data. Low-weight routes can use approximate magnitudes. |

GB10 Default can skip SSD reads when resident experts cover at least 15% of the routed weight. To use all six routes with DSpark and the original Q6_K projections, append these flags to `--config configs/gb10.toml`.

```sh
--no-io-uring --no-dspark-gumbel --no-compact-q4 --ssd-tail-keep 0 --ssd-skip-coverage-pct 0 --decode-experts 6
```

With `--dspark-gumbel`, the draft and target add the same random noise to each vocabulary score at a given generation position. The target still decides every token. This changes the token sequence for a fixed seed. Use the same setting when replaying a request. Greedy decoding, other temperatures, active filters and penalties retain the usual sampling path.

With `--timing`, `predicted_expert_reads` counts submissions, including misses. `prefill_expert_wait_ns` and `decode_expert_wait_ns` measure CPU time waiting in the HIP read-ahead or CUDA direct reader. They exclude other I/O such as IQ refinements. `iq_base_uses`, `iq_upgrades` and `iq_refinement_bytes` count approximate loads, full loads and logical refinement bytes per request. `draft_width_counts` counts timed DSpark trials by proposal cap.

## Refusal suppression

Download all six [UD-IQ2_XXS shards](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/tree/main/UD-IQ2_XXS) into the same directory. Set `first_shard` to the first DeepSeek V4.1 Flash 1214 GGUF shard and `tokenizer_json` to the official tokenizer file. Run the command from the repository root. [Official tokenizer](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/tokenizer.json)

```sh
./target/release/hayase --ds41-text "$first_shard" 16 \
    --uncensor assets/abl/v41-1214-mrfakename.abl "$tokenizer_json" \
    'The capital of France is'
```

The bundled vector is mrfakename’s published `abliteration-edit.npz` converted to Abyss ABL1 format. `--uncensor` enables it for that run. [Source and checksums](assets/abl/README.md) · [MIT license (Copyright (c) 2023 DeepSeek)](assets/abl/LICENSE)

## License

Hayase is licensed under the MIT License. The bundled ggml codebooks and refusal suppression vector retain their own copyright and license notices. [Hayase license](LICENSE) · [ggml license](gpu/LICENSE.ggml) · [Vector license](assets/abl/LICENSE) · [Strata-DS](src/models/deepseek41/strata/LICENSE)

[Usage](gpu/README.md)
