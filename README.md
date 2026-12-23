# Hayase

[日本語](README_ja.md) · [Changelog](CHANGELOG.md)

Hayase is an experimental Rust inference engine for Linux (x86_64 and aarch64).

| GPU | Primary model | Memory | Build |
|---|---|---|---|
| Radeon AI PRO R9700 | DeepSeek V4.1 Flash 1214 · [UD-IQ2_XXS](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/tree/main/UD-IQ2_XXS) | 32 GB VRAM + 128 GB RAM | HIP / ROCm 10.1.0 |
| NVIDIA GB10 | [Mistral 5 Nano](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) · BF16/MXFP4 | 128 GB unified | CUDA 13 |
| NVIDIA GB10 | [Muse-Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) · NVFP4 | 128 GB unified | CUDA 13 + cuBLAS |

## Benchmarks

| GPU and model | Prefill length | Prefill | Decode | Mean KL |
|---|---:|---:|---:|---:|
| R9700 · DeepSeek V4.1 Flash 1214 | 32K | 992 tok/s | 34.24 tok/s | [0.0723 nats](https://huggingface.co/datasets/anoane/anemone-ds41f1214-golden) |
| GB10 · Mistral 5 Nano | 32K | 608.3 tok/s | 45.26 tok/s | — |
| GB10 · Muse-Glimmer 1.5 30B | 32K | 1,050.9 tok/s | 50.63 tok/s | 0.000523 nats |

**Hayase preserves the original precision of Mistral 5 Nano’s weights without further quantization.**

Prefill uses fresh prompts. Decode excludes the wait for each first token. Muse-Glimmer decode uses DFlash-2 over two synthetic conversations of 1,920 generated tokens each.

Muse-Glimmer KL compares Transformers 5.17.0 (official NVFP4 weights unpacked to BF16) to Hayase over the full vocabulary at 512 positions across four short synthetic inputs. The reference and inputs differ from DeepSeek’s, so the KL values are not directly comparable.

Refusal suppression was off on both systems. R9700 used an external expert frequency map. GB10 used greedy decoding.

## Run Mistral 5 Nano on GB10

Place the official checkpoint shards and `tekken.json` in the same directory.

```sh
cargo build --locked --release --features nc-server --bin hayase-server --target-dir target
export HAYASE_API_KEY="$(openssl rand -hex 32)"
./target/release/hayase-server --nc /path/to/model --graph --mtp 2
```

Mistral 5 Nano serves `hayase-nemochonk-nano-95b-a7b` at `127.0.0.1:8091/v1`. It handles one text request at a time with a combined input and output limit of 262,144 tokens. It can reuse matching system instructions, tool definitions and recent prompts across chats while the server is running.

For GSQ-RCO IQ1_M on R9700, pass the first model shard with `--model` and the separate Engram table with `--ple`. The optional `--config configs/r9700-gsq.toml` uses wider integer dot products and WMMA attention scores. For prompt batches of at least 512 tokens it may skip up to three of six routed experts per token. This can change generated text. It keeps the default DSpark verification and memory budgets. Use `--config auto` for all six prompt routes.

Use `--config configs/r9700-gsq-resident.toml` to keep all main-model experts in VRAM or the anonymous RAM cache on HIP. Each layer reserves up to 32 replaceable VRAM slots (`--resident-exchange-slots`, 1–384). Increasing this count requires more host memory. Startup fails if the caches cannot hold all experts. If this happens, reduce the count or use `configs/r9700-gsq.toml`. This setting can change generated text. With DSpark, the preset uses a confidence threshold of 0.30 and keeps up to four host routes during verification. For the same placement with the original verification settings, add `--dspark-confidence 0.35 --host-tail-keep 5`.

To try the experimental R9700 preset, replace `--config auto` with `--config configs/r9700-sparse.toml`. It requires DSpark and a 128 GB host. It requests up to 105 GiB of host expert cache and leaves 9 GiB available when pinning is off. Prompt batches of 512 or more tokens may drop up to three of six routed experts per token. Verification windows use a group score and a minimum retained weight. Generated text can change, especially after long prompts. Use `--config auto` to restore the default settings.

For optional refusal suppression, [download the edit file (about 1 MB)](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored/resolve/main/abliteration_edit.safetensors) and add `--uncensor /path/to/abliteration_edit.safetensors` at startup.

Mistral 5 Nano chat defaults to greedy decoding. For sampling, try `{"temperature":0.8,"top_p":0.95,"seed":42}`. Zero temperature picks the highest score. A truncation filter alone defaults to unit temperature. Other supported fields include `top_k`, `min_p`, `repetition_penalty`, `frequency_penalty`, `presence_penalty`.

## Run Muse-Glimmer on GB10

Download the [official NVFP4 model](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4). For the benchmark configuration, put the [DFlash-2 assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant) in a separate directory. Omit the `HAYASE_MUSE_ASSISTANT` line to run without it.

```sh
cargo build --locked --release --features muse-server --bin hayase-server --target-dir target
export HAYASE_API_KEY="$(openssl rand -hex 32)"
export HAYASE_MUSE_ASSISTANT=/path/to/Muse-Glimmer-1.5-30B-NVFP4-assistant
./target/release/hayase-server --muse /path/to/Muse-Glimmer-1.5-30B-NVFP4
```

Point an OpenAI-compatible client at `http://127.0.0.1:8092/v1` with model `Muse-Glimmer-1.5-30B-NVFP4` and the key in `HAYASE_API_KEY`. Input and output share a 262,144-token limit. Images can occupy up to 8,192 tokens in total. Chat requires the official `chat_template.jinja`.

Decoding defaults to greedy. Sampling uses the main model alone. Chat supports function calling via `tools` and inline PNG and JPEG data URLs via `image_url`. Set `reasoning_effort` to `low`, `medium`, `high` or `xhigh` (default).

For optional refusal suppression, download the [Muse-Glimmer edit (5.6 MB)](https://huggingface.co/mrfakename/Muse-Glimmer-1.5-30B-abliterated/resolve/main/abliteration-edit.npz) and append `--uncensor /path/to/abliteration-edit.npz` at launch. It is off by default.

## Start the DeepSeek OpenAI-compatible server on R9700

Install Rust and the GPU toolkit. Download all GGUF shards to one directory, the official [tokenizer](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/tokenizer.json) and the matching DSpark weights. Run from the repository root with your file paths.

```sh
cargo build --locked --release --features hip,deepseek-recipe --bin hayase-server --target-dir target

export HAYASE_MODEL_ID=hayase-deepseek-v4.1-flash-1214
export HAYASE_API_KEY="$(openssl rand -hex 32)"
export HAYASE_CHAT_BACKEND=recipe
./target/release/hayase-server --config auto \
  --model /path/to/first-shard.gguf \
  --stream-json /path/to/tokenizer.json \
  --dspark /path/to/dspark.gguf
```

[ISTA-DASLab GSQ-RCO IQ1_M](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF) ships as five model shards and a separate Engram table. Keep the five shards together, pass the first to `--model`, and add `--ple /path/to/DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf` to the command above. The corresponding configuration key is `paths.ple`. Omit this option when the checkpoint already includes Engram.

For `--dspark`, use the 1214 Q2K-Q4K draft or the accompanying `dspark-DeepSeek-V4.1-Flash-1214-MXFP4.gguf`. The MXFP4 draft uses more memory. On the R9700, add `--vram-cache-mib 21824 --host-expert-cache-mib 100800 --dspark-host-cache-mib 6900` to shift memory from the target to the drafter.

The default and experimental R9700 presets use `builtin:hayase-1214` for
expert placement and DSpark verification. Both tables come from the same
[405,000 public corpus tokens](tools/expert-profile/README.md) processed with
Flash 1214 UD-IQ2_XXS. Initial placement in VRAM and RAM ranks experts by total
hits. The verification map lists experts with a selection rate below 0.25%
averaged equally across six domains. Skipping routes can change generated text.

Both R9700 presets enable `--route-history`. During generation, when the cache
chooses to evict a RAM-backed expert from VRAM, ClassLRU picks among those
experts using recency and frequency. Each expert counts at most once per
verification window. Counts decay with a half-life of 128 positions processed
by the main model. Prefill and eviction of SSD-only experts are unchanged.

With these presets, pass `--dspark-cold-map none` to disable just the map or
`--dspark-cold-map /path/to/map.json` to supply your own. Selecting another
ranking, including the previous `--expert-profile builtin:strata-ds`, also
turns off automatic map selection.

With the default R9700 preset and DSpark, add `--dspark-skip-lone-ssd`
to reduce SSD reads during generation. In verification windows of two to
five positions, a layer can skip its last disk read if only one route
needs it, that route is weak and ranked below first, and enough weight
remains at that position. This can change the output. The option is off
by default and conflicts with adaptive verification in the sparse preset.

If Linux moves expert pages and [the GPU queue stalls](https://github.com/papamitra/hayase/issues/1), try `HAYASE_PIN_HOST_EXPERTS=1` when launching the CLI or server. This asks Linux to pin anonymous expert caches of at least 1 GiB using `io_uring`. It is off by default. Pinned RAM cannot be reclaimed while the cache is in use, and startup may take longer.

With pinning requested, Hayase leaves at least 16 GiB of the available RAM out of the cache budget, including with the experimental preset. On a 128 GB R9700 host, a larger cache stalled startup even with sufficient lockable memory. A smaller cache can increase SSD reads and affect routing decisions. Pinning does not prevent every GPU queue eviction.

Allow enough `RLIMIT_MEMLOCK` for both the main and DSpark caches. We tested the default R9700 preset with DSpark and a 112 GiB limit for the inference process. Check the limit with `ulimit -l` (KiB in Bash) and actual pins under `VmPin` in `/proc/PID/status`. If pinning fails, Hayase warns and continues with the usual HIP allocation or registration for that cache. File-backed caches are unaffected.

For optional refusal suppression with DeepSeek Flash 1214, use the bundled vector by adding `--uncensor assets/abl/v41-1214-mrfakename.abl` at startup.

Check `GET /health` at `http://127.0.0.1:8091`. Use `HAYASE_API_KEY` as the bearer token for `/v1/models` and `/v1/chat/completions`. Thinking is on by default.

## License

Hayase draws on [Abyss](https://github.com/zephel01/Abyss) and [Strata-DS](https://github.com/Jackwwg83/Strata-DS) for inference design and performance optimizations.

Hayase is licensed under the MIT License. The bundled ggml codebooks and refusal suppression vector retain their own copyright and license notices. [Hayase license](LICENSE) · [ggml license](gpu/LICENSE.ggml) · [Vector license](assets/abl/LICENSE) · [Strata-DS](src/models/deepseek41/strata/LICENSE)
