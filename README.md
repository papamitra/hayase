# Hayase

[日本語](README_ja.md)

Hayase is an experimental LLM inference engine written in Rust for Linux on amd64 (x86_64) and aarch64.

Hayase draws heavily on the [Abyss](https://github.com/zephel01/Abyss) implementation for inference design and performance optimizations.

## Test systems

We tested DeepSeek V4.1 Flash 1017 (GGUF, `UD-IQ2_XXS`) with synthetic prompts on both systems.

| Hardware | OS | Memory | Storage | Backend |
|---|---|---|---|---|
| AMD Ryzen 5 7500F + Radeon AI PRO R9700 | Ubuntu 26.04.1 LTS (x86_64) | 128 GB RAM + 32 GB VRAM | 2 NVMe SSDs | HIP (`gfx1201`) |
| NVIDIA GB10 | Ubuntu 24.04.5 LTS (aarch64) | 128 GB unified memory | 1 NVMe SSD | CUDA 13.0 (`sm_121`) |

## Build

With Rust, Cargo, and the GPU toolkit installed, run the command for your GPU from the repository root.

```sh
# R9700 with ROCm 10.1.0
cargo build --locked --release --features hip --target-dir target

# GB10 with CUDA 13
cargo build --locked --release --features cuda --target-dir target
```

## Optional disk expert pruning

With a routed Q8 cache, `--disk-keep 3 --disk-skip-below 0.15` protects the top three routes and any route carrying at least 15% of the normalized weight. Hayase skips an uncached expert only if all uses in the current batch fall below both thresholds. Shared experts and cached experts are retained. The remaining weights keep their original scale.

CUDA keeps all six routes by default. HIP defaults to `--tail-skip-w 0.02` with cached Q8. Use `--tail-skip-w 0` to disable that threshold. Using `--disk-keep 2` alone protects only the top two ranks on cache misses. This approximation applies to prompt processing, decoding and target verification. Outputs can vary with cache contents and batch boundaries. It cannot be combined with `--max-cold-share`. In TOML, use `disk_keep` and `disk_skip_below` under `[engine]`. The `--timing` summary counts skipped uses in `skipped_disk_routes`, including rejected verification positions.

With both policies enabled, `--ssd-tail-keep` (including its optional `--ssd-skip-coverage-pct` threshold) takes precedence for single-token batches and speculative verification. Multi-token prompt batches continue to use `--disk-keep` and `--disk-skip-below`.

`configs/gb10-fast.toml` opts into approximate decoding with DSpark. Supply the model, expert profile and draft checkpoint paths. During decoding and verification, Hayase keeps all cached routes. If they cover at least 15% of the six routed weights at a position, it skips every disk-only route there. Otherwise it also protects any expert ranked first anywhere in the verification window. The shared expert is always computed. The 15% threshold does **not** cap the discarded weight.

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
