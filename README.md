# Hayase

[日本語](README_ja.md) · [Changelog](CHANGELOG.md)

Hayase is an experimental LLM inference engine written in Rust for Linux on amd64 (x86_64) and aarch64.

**Model support is currently narrow.** Hayase is built and tested almost exclusively for DeepSeek V4.1 Flash 1017 in the [`UD-IQ2_XXS`](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF/tree/main/UD-IQ2_XXS) GGUF format. Other models and quantizations may not work.

Hayase draws on [Abyss](https://github.com/zephel01/Abyss) and [Strata-DS](https://github.com/Jackwwg83/Strata-DS) for inference design and performance optimizations.

## Test systems

We tested DeepSeek V4.1 Flash 1017 (GGUF, `UD-IQ2_XXS`) with synthetic prompts and public data on both systems.

| Hardware | OS | Memory | Storage | Backend |
|---|---|---|---|---|
| AMD Ryzen 5 7500F + Radeon AI PRO R9700 | Ubuntu 26.04.1 LTS (x86_64) | 128 GB RAM + 32 GB VRAM | 2 NVMe SSDs | HIP (`gfx1201`) |
| NVIDIA GB10 | Ubuntu 24.04.5 LTS (aarch64) | 128 GB unified memory | 1 NVMe SSD | CUDA 13.0 (`sm_121`) |

## Preset benchmarks

Throughput is in tokens per second. Both R9700 balanced rows use the previous 8,192-token chunk size. We measured the 0.3.1 default and classic once each. Other rows show 0.3.0 speeds and earlier KL measurements. A dash indicates an unmeasured value.

| GPU | Preset | PP4K | PP16K | Decode | Mean KL (nats/token) ↓ |
|---|---|---:|---:|---:|---:|
| R9700 | balanced (8K chunks, route history) | 458.57 | — | 35.36 | 0.2635 |
| R9700 | balanced, 8K chunks with `--no-route-history` (0.3.1 default) | 453.32 | — | 35.87 | 0.2720 |
| R9700 | [`r9700-classic.toml`](configs/r9700-classic.toml) (0.3.0 default) | 324.96 | — | 42.33 | 0.3315 |
| R9700 | [`r9700-fast.toml`](configs/r9700-fast.toml) | 503.33 | 653.38 | 41.54 | 0.3761 |
| R9700 | [`r9700-direct.toml`](configs/r9700-direct.toml) | 236.54 | 253.74 | 16.11 | 0.2271 |
| GB10 | [`gb10.toml`](configs/gb10.toml) (default) | 40.56 | 41.94 | 7.86 | 0.2341 |
| GB10 | [`gb10-fast.toml`](configs/gb10-fast.toml) | 128.57 | 132.40 | 22.67 | 0.3655 |

The R9700 default is long (`auto`, [`r9700.toml`](configs/r9700.toml) or [`r9700-long.toml`](configs/r9700-long.toml)). It skips upper layers in eligible intermediate chunks and keeps six routes with WMMA in computed prefill layers. Use `--config configs/r9700-balanced.toml` for the previous preset. The balanced numbers above do not measure long.

Long and balanced process up to 16,384 tokens per chunk and budget 22,080 MiB of VRAM for cached weights. Use `--prefill-chunk 8192 --vram-cache-mib 24640` with balanced to restore the previous width and cache size.

In a separate R9700 test with ABL1 and DSpark enabled, we ran three 16K prompts twice with no KV reuse and 256 output tokens per prompt. PP16K rose from 559.38 to 624.24 tok/s and mean time to first token fell from 29.29 to 26.25 seconds. SSD reads during generation increased from 11.09 to 12.70 GiB per three prompts.

- **PP4K and PP16K** measure prefill on synthetic conversations, Hayase Rust code and synthetic operations reports. At each length (4,096 or 16,384 tokens), we divide total input tokens across the three prompts by total prefill time, including computation of the first output token.
- **Decode** uses greedy generation up to 256 tokens per 4K prompt. We divide actual output tokens by total generation time, excluding the first token and its computation for each prompt. The 16K runs stop after one token.
- **KL** uses [brandonmusic's teacher logits](https://huggingface.co/datasets/brandonmusic/DeepSeek-V4.1-Flash-1017-Teacher-Logits/tree/68379d81e1d7c4fd7569b8499adc3ff7c7179362) from the [official DeepSeek weights](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/tree/1bae0e1088993b9b82de08f59de5be5a34e42170). A separate pass feeds the published continuation tokens and averages full-vocabulary KL(teacher ‖ Hayase) over 128 positions per input, 512 in total. Lower values indicate closer distributions. This measures neither task accuracy nor DSpark verification quality.

The GB10 default uses all six routes with DSpark and disk expert pruning disabled. On R9700, `r9700-direct.toml` skips disk-only experts below 2% routing weight.

<details>
<summary>Reproduction and data sources</summary>

Each preset ran in one process with one stream. Timings include SSD reads and exclude model loading and a 512-token warmup. Three 4K prompts contributed 765 decode tokens per preset. The 8K balanced row with route history uses the second speed run with settings equivalent to `r9700.toml --route-history` on eaf89a3. The 0.3.1 default and classic runs stopped after 4K on 58070a6. The other runs on 0.3.0 continued with three 16K prompts.

```sh
cargo build --locked --release --features hip,server --target-dir target --bins
python3 tools/speed_bench.py ./target/release/hayase "$tokenizer" \
  --config configs/r9700-balanced.toml --model "$first_shard" \
  --expert-profile "$expert_profile" --expert-mirror "$mirror_dir" --dspark "$draft"
```

For GB10, replace `hip` with `cuda` and omit `--expert-mirror`. Change `--config` for each row. Pass `--dspark` (Q2K-Q4K) only for `r9700-balanced.toml`, `r9700-classic.toml`, `r9700-fast.toml` and `gb10-fast.toml`. ABL1 was off. Each preset starts a fresh process. KV state resets between inputs. The expert cache persists within a process and can affect speed and approximate results.

KL uses four public 1,920-token prefixes. On 58070a6, add `--host-tail-keep 4 --wmma-dense --wmma-experts` to that revision’s `r9700.toml` to reproduce the 0.3.1 default. Classic uses that revision’s default. Other KL results used 541cee6 for R9700 (today’s fast was then `r9700.toml`) and f1c55e4 for GB10. Use Python 3.11+ and about 4.24 GB of free space for reference data. Set the paths to the model, expert profile, SSD mirror and draft checkpoint.

```sh
cargo build --locked --release --features hip,teacher-bench --target-dir target
python3 tools/teacher_bench.py --fetch target/teacher
./target/release/hayase --config configs/r9700-balanced.toml --model "$first_shard" \
  --expert-profile "$expert_profile" --expert-mirror "$mirror_dir" --dspark "$draft" \
  --max-tokens 128 --timing --teacher-dir target/teacher \
  >target/scores.jsonl 2>target/timing.jsonl
python3 tools/teacher_bench.py --summarize target/scores.jsonl target/timing.jsonl
```

Both machines used an external expert profile with SHA-256 `2fe610def36128ecfb4e250d8d886b9586e86abcdf4c0b834f5bb3b148af72f5`. The script fetches and verifies the published logits (MIT) by SHA-256. Upstream terms apply to the inputs.

[000 NVIDIA Agentic](https://huggingface.co/datasets/nvidia/Nemotron-SFT-Agentic-v2), [076 Nebius SWE-agent](https://huggingface.co/datasets/nebius/SWE-agent-trajectories), [248 NVIDIA Competitive Programming](https://huggingface.co/datasets/nvidia/Nemotron-SFT-Competitive-Programming-v2), [296 NVIDIA Chat](https://huggingface.co/datasets/nvidia/Nemotron-SFT-Instruction-Following-Chat-v3) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).

</details>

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
export HAYASE_CHAT_TEMPLATE=/path/to/chat_template.jinja
export HAYASE_API_KEY="$(openssl rand -hex 32)"
./target/release/hayase-server --config configs/gb10-fast.toml \
  --model "$first_shard" --stream-json "$tokenizer" \
  --expert-profile "$profile" --dspark "$draft"
```

To render DeepSeek V4.1 prompts with the official [deepseek-recipe](https://github.com/deepseek-ai/deepseek-recipe), build with `cuda,deepseek-recipe` or `hip,deepseek-recipe` and set `HAYASE_CHAT_BACKEND=recipe`. No Jinja file is needed. With this build, leaving the backend unset selects Jinja when `HAYASE_CHAT_TEMPLATE` is present and Recipe otherwise. Recipe treats literal special-token spellings in message text as ordinary text, which can change input IDs. Hayase still runs inference and parses the output.

For R9700 use `hip,server` and `configs/r9700.toml`. Add `--expert-mirror` for a second SSD. The defaults are `127.0.0.1:8091` and model ID `hayase-deepseek-v4.1-flash-1017`. Override them with `HAYASE_BIND` and `HAYASE_MODEL_ID`. The listener uses HTTP. Use a TLS proxy for remote access.

Set `HAYASE_MODEL_ALIAS` to accept one previous model ID in chat requests. Both responses and `/v1/models` report only the active ID.

Set `HAYASE_ALLOWED_IPS` to a comma-separated list of client IP addresses to restrict all endpoints, including health checks. Without it, the listener accepts any peer. Under systemd, `Type=notify` waits for model readiness. The health response includes `context` and `busy` (running or queued work).

- Check readiness with `GET /health`. Both `GET /v1/models` and `POST /v1/chat/completions` require `Authorization: Bearer <value of HAYASE_API_KEY>`.
- One request runs at a time with room for two waiting requests. Waiting longer than 30 seconds for a worker returns HTTP 429. The server caps `max_tokens` or `max_completion_tokens` at the configured limit and remaining context. Set `stream: true` for SSE. Disconnecting cancels inference.
- Thinking is on by default. Omit `reasoning_effort` or set it to `null` or `"auto"` to use the chat template’s default effort. For direct answers set it to `"none"` or set `chat_template_kwargs.enable_thinking` to `false`.
- Explicit effort levels are `low`, `medium`, `high`, `max` (50, 62, 75, 100) or an integer from 1 to 100. The server returns reasoning in `reasoning_content` and the answer in `content`. Function tools support `auto` and `none` for `tool_choice`.
- Text requests in one process reuse identical token prefixes across sessions. The server keeps one checkpoint for system instructions and tool definitions before the first user turn, rounded down to a multiple of 128 tokens. See `usage.prompt_tokens_details.cached_tokens`. For SSE enable `stream_options.include_usage`. Pass `--no-reuse-prefix` to avoid sharing cached prefixes between users or to enable tracing.
- Images require an external SVE1 encoder. Set `HAYASE_VISION_ENCODER`, `HAYASE_MMPROJ` and `HAYASE_VISION_MODEL` to the executable, projection weights and the same first model shard. Use Base64 JPEG, PNG or WebP data URLs in `image_url.url`. Limits are 24 MiB per body, 10 MiB per image and 16 images.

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

CUDA keeps all six routes by default. HIP defaults to `--tail-skip-w 0.02` with cached Q8. Use `--tail-skip-w 0` to disable that threshold. Using `--disk-keep 2` alone protects only the top two ranks on cache misses. This approximation applies to prompt processing, decoding and target verification. Outputs can vary with cache contents and batch boundaries. It cannot be combined with `--max-cold-share`. In TOML, use `disk_keep` and `disk_skip_below` under `[engine]`. The `--timing` summary counts skipped uses in `skipped_disk_routes`, including rejected verification positions.

With both policies enabled, `--ssd-tail-keep` (including its optional `--ssd-skip-coverage-pct` threshold) takes precedence for single-token batches and speculative verification. Multi-token prompt batches continue to use `--disk-keep` and `--disk-skip-below`.

`configs/gb10-fast.toml` opts into approximate decoding with DSpark. Supply the model, expert profile and draft checkpoint paths. During decoding and verification, Hayase keeps all cached routes. If they cover at least 15% of the six routed weights at a position, it skips every disk-only route there. Otherwise it also protects any expert ranked first anywhere in the verification window. The shared expert is always computed. The 15% threshold does **not** cap the discarded weight.

For faster prompt processing, `configs/gb10-prefill.toml` extends `gb10-fast.toml`. Multi-token prompt batches keep all cached routes. Hayase reads an uncached expert if any position ranks it first or second or gives it at least 20% of the routed weight. This approximation can change generated text. Decoding and draft verification retain the routing rules of `gb10-fast.toml`. To reproduce the earlier four-route experiment, use `--config configs/gb10-fast.toml --prefill-experts 4`.

## Expert cache and experimental inference options

For long text on R9700, pass `--config configs/r9700-long.toml` with the same model, profile and draft paths as balanced. It enables `--skip-interior` without moving chunk boundaries. A prompt that fits in one chunk cannot benefit from this skip. During decode and verification, eligible local experts covering at least 60% of the routed weight allow all disk reads for that position to be skipped. Below that threshold, disk-only experts through rank two are eligible. Batched verification can share experts across positions.

R9700 balanced and long enable route history by default. Use `--no-route-history` or set `route_history = false` under `[cache]` to restore the 0.3.1 eviction policy. The other options below are off in all presets except for `--skip-interior` in long. Cache-dependent pruning and batched verification can change outputs when cache contents or batch boundaries change.

| CLI | TOML key | Behavior |
| --- | --- | --- |
| `--skip-interior` | `engine.skip_interior` | With `--prompt-skip`, stop eligible intermediate text chunks after storing layer 20 KV and index keys. System checkpoints stay complete. An edit can reuse a partial checkpoint only when its next batch rebuilds all missing upper layers. Short edits that cross that checkpoint may need a longer replay. Approximate decode can change as different experts stay cached. |
| `--rebuild-upper-cache` | `engine.rebuild_upper_cache` | Requires `--prompt-skip`. When a later text chunk replaces the upper KV state, clear dynamic expert slots and routing history from layer 20 onward. Pinned weights stay resident. Enable on both sides when comparing `--skip-interior` on and off. This can increase SSD reads and change approximate decode. Off by default. |
| `--layer-lookahead` | `io.layer_lookahead` | Predict missing experts before attention using the expert profile and recent prompt batches. Requires GPU residuals. Use HIP with io_uring, expert read ahead and chunks ≥2048, or CUDA with parallel direct reads, no io_uring and chunks ≥512. Incorrect predictions can increase I/O. |
| `--route-history` | `cache.route_history` | Use recent routing weights to choose eviction victims in the routed cache. History lasts for the engine lifetime. |
| `--cost-draft` | `speculative.cost_draft` | Adjust the DSpark proposal cap per request using measured time per committed token. Requires a draft checkpoint. |
| `--wide-iq-gate` | `gpu.wide_iq_gate` | On R9700 with `--wmma-experts`, use WMMA for fused IQ2_XXS and IQ1_S gate/up batches above 128 positions. This changes rounding and may change generated tokens. |
| `--iq-reuse` | `gpu.iq_reuse` | Reuse packed weights across short groups of rows on HIP. |
| `--cluster-index` | `engine.cluster_index` | Approximate upper-layer attention by probing 1,024 blocks instead of 2,048 beyond 24,576 positions on HIP or 16,384 on CUDA. |
| `--adaptive-iq-mib 512` | `cache.adaptive_iq_mib` | Set a RAM budget in MiB for signs, scales and scratch for selected disk-only IQ experts. Requires an expert profile and a writable `TMPDIR` supporting anonymous temporary files (`O_TMPFILE`). Allow up to twice the budget for temporary refinement data. Low-weight routes can use approximate magnitudes. |

With `--timing`, `predicted_expert_reads` counts submissions, including misses. `prefill_expert_wait_ns` and `decode_expert_wait_ns` measure CPU time waiting in the HIP read-ahead or CUDA direct reader. They exclude other I/O such as IQ refinements. `iq_base_uses`, `iq_upgrades` and `iq_refinement_bytes` count approximate loads, full loads and logical refinement bytes per request. `draft_width_counts` counts timed DSpark trials by proposal cap.

## Refusal suppression

Download all six [UD-IQ2_XXS shards](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF/tree/main/UD-IQ2_XXS) into the same directory. Set `first_shard` to the first DeepSeek V4.1 Flash 1017 GGUF shard and `tokenizer_json` to the official tokenizer file. Run the command from the repository root. [Official tokenizer](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/1bae0e1088993b9b82de08f59de5be5a34e42170/tokenizer.json)

```sh
./target/release/hayase --ds41-text "$first_shard" 16 \
    --uncensor assets/abl/v41-mrfakename.abl "$tokenizer_json" \
    'The capital of France is'
```

The bundled vector is mrfakename’s published `abliteration-edit.npz` converted to Abyss ABL1 format. `--uncensor` enables it for that run. [Source and checksums](assets/abl/README.md) · [MIT license (Copyright (c) 2023 DeepSeek)](assets/abl/LICENSE)

## License

Hayase is licensed under the MIT License. The bundled ggml codebooks and refusal suppression vector retain their own copyright and license notices. [Hayase license](LICENSE) · [ggml license](gpu/LICENSE.ggml) · [Vector license](assets/abl/LICENSE)

[Usage](gpu/README.md)
