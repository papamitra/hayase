# Hayase

[日本語](README_ja.md) · [Changelog](CHANGELOG.md)

Hayase is an experimental LLM inference engine written in Rust for Linux on amd64 (x86_64) and aarch64.

**Model support is currently narrow.** Hayase is built and tested almost exclusively for DeepSeek V4.1 Flash 1017 in the `UD-IQ2_XXS` GGUF format. Other models and quantizations may not work.

Hayase draws on [Abyss](https://github.com/zephel01/Abyss) and [Strata-DS](https://github.com/Jackwwg83/Strata-DS) for inference design and performance optimizations.

## Test systems

We tested DeepSeek V4.1 Flash 1017 (GGUF, `UD-IQ2_XXS`) with synthetic prompts and public data on both systems.

| Hardware | OS | Memory | Storage | Backend |
|---|---|---|---|---|
| AMD Ryzen 5 7500F + Radeon AI PRO R9700 | Ubuntu 26.04.1 LTS (x86_64) | 128 GB RAM + 32 GB VRAM | 2 NVMe SSDs | HIP (`gfx1201`) |
| NVIDIA GB10 | Ubuntu 24.04.5 LTS (aarch64) | 128 GB unified memory | 1 NVMe SSD | CUDA 13.0 (`sm_121`) |

## Preset benchmarks

Throughput in tokens per second, measured once per preset with Hayase 0.3.0. The KL column shows earlier measurements for reference.

| GPU | Preset | PP4K | PP16K | Decode | Prior mean KL (nats/token) ↓ |
|---|---|---:|---:|---:|---:|
| R9700 | [`r9700.toml`](configs/r9700.toml) (default) | 322.64 | 403.83 | 42.23 | 0.3315 |
| R9700 | [`r9700-fast.toml`](configs/r9700-fast.toml) | 503.33 | 653.38 | 41.54 | 0.3761 |
| R9700 | [`r9700-direct.toml`](configs/r9700-direct.toml) | 236.54 | 253.74 | 16.11 | 0.2271 |
| GB10 | [`gb10.toml`](configs/gb10.toml) (default) | 40.56 | 41.94 | 7.86 | 0.2341 |
| GB10 | [`gb10-fast.toml`](configs/gb10-fast.toml) | 128.57 | 132.40 | 22.67 | 0.3655 |

- **PP4K and PP16K** measure prefill on synthetic conversations, Hayase Rust code and synthetic operations reports. At each length (4,096 or 16,384 tokens), we divide total input tokens across the three prompts by total prefill time, including computation of the first output token.
- **Decode** uses greedy generation up to 256 tokens per 4K prompt. We divide actual output tokens by total generation time, excluding the first token and its computation for each prompt. The 16K runs stop after one token.
- **KL** uses [brandonmusic's teacher logits](https://huggingface.co/datasets/brandonmusic/DeepSeek-V4.1-Flash-1017-Teacher-Logits/tree/68379d81e1d7c4fd7569b8499adc3ff7c7179362) from the [official DeepSeek weights](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/tree/1bae0e1088993b9b82de08f59de5be5a34e42170). A separate pass feeds the published continuation tokens and averages full-vocabulary KL(teacher ‖ Hayase) over 128 positions per input, 512 in total. Lower values indicate closer distributions. This measures neither task accuracy nor DSpark verification quality.

The GB10 default uses all six routes with DSpark and disk expert pruning disabled. On R9700, `r9700-direct.toml` skips disk-only experts below 2% routing weight.

<details>
<summary>Reproduction and data sources</summary>

Run from the root of the 0.3.0 checkout. Each preset uses one stream. We exclude model loading and a 512-token warmup, then run the three 4K prompts followed by the three 16K prompts. Timing includes SSD reads. Each preset contributed 765 decode tokens (3 × 255).

```sh
cargo build --locked --release --features hip,server --target-dir target --bins
python3 tools/speed_bench.py ./target/release/hayase "$tokenizer" \
  --config configs/r9700.toml --model "$first_shard" \
  --expert-profile "$expert_profile" --expert-mirror "$mirror_dir" --dspark "$draft"
```

For GB10, replace `hip` with `cuda` and omit `--expert-mirror`. Change `--config` for each row. Pass `--dspark` (Q2K-Q4K) only for `r9700.toml`, `r9700-fast.toml` and `gb10-fast.toml`. ABL1 was off. Each preset starts a fresh process. KV state resets between inputs. The expert cache persists within a process and can affect speed and approximate results.

KL uses four public 1,920-token prefixes. On R9700, use the historical `r9700-fast.toml` for today's default and the historical `r9700.toml` for today's fast preset. The KL measurements used `541cee65beca6df58b402600f6077c7b53ae2530` for R9700 and `f1c55e453b741447437b7c365addf512bf518eae` for GB10. Use Python 3.11+ and about 4.24 GB of free space for reference data. Set the paths to the model, expert profile, SSD mirror and draft checkpoint.

```sh
cargo build --locked --release --features hip,teacher-bench --target-dir target
python3 tools/teacher_bench.py --fetch target/teacher
./target/release/hayase --config configs/r9700.toml --model "$first_shard" \
  --expert-profile "$expert_profile" --expert-mirror "$mirror_dir" --dspark "$draft" \
  --max-tokens 128 --timing --teacher-dir target/teacher \
  >target/scores.jsonl 2>target/timing.jsonl
python3 tools/teacher_bench.py --summarize target/scores.jsonl target/timing.jsonl
```

Both machines used an external expert profile with SHA-256 `2fe610def36128ecfb4e250d8d886b9586e86abcdf4c0b834f5bb3b148af72f5`. The script fetches and verifies the published logits (MIT) by SHA-256. Upstream terms apply to the inputs.

[000 NVIDIA Agentic](https://huggingface.co/datasets/nvidia/Nemotron-SFT-Agentic-v2), [076 Nebius SWE-agent](https://huggingface.co/datasets/nebius/SWE-agent-trajectories), [248 NVIDIA Competitive Programming](https://huggingface.co/datasets/nvidia/Nemotron-SFT-Competitive-Programming-v2), [296 NVIDIA Chat](https://huggingface.co/datasets/nvidia/Nemotron-SFT-Instruction-Following-Chat-v3) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).

</details>

## Build

With Rust, Cargo, and the GPU toolkit installed, run the command for your GPU from the repository root.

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

For R9700 use `hip,server` and `configs/r9700.toml`. Add `--expert-mirror` for a second SSD. The defaults are `127.0.0.1:8091` and model ID `hayase-deepseek-v4.1-flash-1017`. Override them with `HAYASE_BIND` and `HAYASE_MODEL_ID`. The listener uses HTTP. Use a TLS proxy for remote access.

Set `HAYASE_ALLOWED_IPS` to a comma-separated list of client IP addresses to restrict all endpoints, including health checks. Without it, the listener accepts any peer. Under systemd, `Type=notify` waits for model readiness. The health response includes `context` and `busy` (running or queued work).

- Check readiness with `GET /health`. Both `GET /v1/models` and `POST /v1/chat/completions` require `Authorization: Bearer <value of HAYASE_API_KEY>`.
- One request runs at a time with room for two waiting requests. Waiting longer than 30 seconds for a worker returns HTTP 429. Generation is greedy. The server caps `max_tokens` or `max_completion_tokens` at the configured limit and remaining context. Set `stream: true` for SSE. Disconnecting cancels inference.
- Thinking is on by default. Omit `reasoning_effort` or set it to `null` or `"auto"` to use the chat template’s default effort. For direct answers set it to `"none"` or set `chat_template_kwargs.enable_thinking` to `false`.
- Explicit effort levels are `low`, `medium`, `high`, `max` (50, 62, 75, 100) or an integer from 1 to 100. The server returns reasoning in `reasoning_content` and the answer in `content`. Function tools support `auto` and `none` for `tool_choice`.
- Text requests in one process reuse identical token prefixes across sessions. The server keeps one checkpoint for system instructions and tool definitions before the first user turn, rounded down to a multiple of 128 tokens. See `usage.prompt_tokens_details.cached_tokens`. For SSE enable `stream_options.include_usage`. Pass `--no-reuse-prefix` to avoid sharing cached prefixes between users or to enable tracing.
- Images require an external SVE1 encoder. Set `HAYASE_VISION_ENCODER`, `HAYASE_MMPROJ` and `HAYASE_VISION_MODEL` to the executable, projection weights and the same first model shard. Use Base64 JPEG, PNG or WebP data URLs in `image_url.url`. Limits are 24 MiB per body, 10 MiB per image and 16 images.

## GPU expert cache

With an expert profile, set `cache.placement_base_mib` (`--placement-base-mib`) to the previous weight budget and `cache.vram_mib` (`--vram-cache-mib`) to the new limit. Hayase keeps the original slots and pins, then ranks the next uncovered expert in each layer by profiled uses per byte. Extra slots are replaceable. If allocation fails, it retries at the base budget before shrinking further.

The 262,144-token presets redirect the 384 MiB saved by FP16 KV to weights. To restore the previous limit, pass `--vram-cache-mib 97100` on GB10 or `--vram-cache-mib 24640` on R9700. Set `--placement-base-mib 0` to recalculate placement for the full budget. `--timing` reports the allocated slot count in `routed_cache_slots`.

## Optional disk expert pruning

With a routed Q8 cache, `--disk-keep 3 --disk-skip-below 0.15` protects the top three routes and any route carrying at least 15% of the normalized weight. Hayase skips an uncached expert only if all uses in the current batch fall below both thresholds. Shared experts and cached experts are retained. The remaining weights keep their original scale.

CUDA keeps all six routes by default. HIP defaults to `--tail-skip-w 0.02` with cached Q8. Use `--tail-skip-w 0` to disable that threshold. Using `--disk-keep 2` alone protects only the top two ranks on cache misses. This approximation applies to prompt processing, decoding and target verification. Outputs can vary with cache contents and batch boundaries. It cannot be combined with `--max-cold-share`. In TOML, use `disk_keep` and `disk_skip_below` under `[engine]`. The `--timing` summary counts skipped uses in `skipped_disk_routes`, including rejected verification positions.

With both policies enabled, `--ssd-tail-keep` (including its optional `--ssd-skip-coverage-pct` threshold) takes precedence for single-token batches and speculative verification. Multi-token prompt batches continue to use `--disk-keep` and `--disk-skip-below`.

`configs/gb10-fast.toml` opts into approximate decoding with DSpark. Supply the model, expert profile and draft checkpoint paths. During decoding and verification, Hayase keeps all cached routes. If they cover at least 15% of the six routed weights at a position, it skips every disk-only route there. Otherwise it also protects any expert ranked first anywhere in the verification window. The shared expert is always computed. The 15% threshold does **not** cap the discarded weight.

For faster prompt processing, `configs/gb10-prefill.toml` extends `gb10-fast.toml`. Multi-token prompt batches keep all cached routes. Hayase reads an uncached expert if any position ranks it first or second or gives it at least 20% of the routed weight. This approximation can change generated text. Decoding and draft verification retain the routing rules of `gb10-fast.toml`. To reproduce the earlier four-route experiment, use `--config configs/gb10-fast.toml --prefill-experts 4`.

## Refusal suppression

Set `first_shard` to the first DeepSeek V4.1 Flash 1017 GGUF shard and `tokenizer_json` to the official tokenizer file. Run the command from the repository root. [Official tokenizer](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/1bae0e1088993b9b82de08f59de5be5a34e42170/tokenizer.json)

```sh
./target/release/hayase --ds41-text "$first_shard" 16 \
    --uncensor assets/abl/v41-mrfakename.abl "$tokenizer_json" \
    'The capital of France is'
```

The bundled vector is mrfakename’s published `abliteration-edit.npz` converted to Abyss ABL1 format. `--uncensor` enables it for that run. [Source and checksums](assets/abl/README.md) · [MIT license (Copyright (c) 2023 DeepSeek)](assets/abl/LICENSE)

## License

Hayase is licensed under the MIT License. The bundled ggml codebooks and refusal suppression vector retain their own copyright and license notices. [Hayase license](LICENSE) · [ggml license](gpu/LICENSE.ggml) · [Vector license](assets/abl/LICENSE)

[Usage](gpu/README.md)
