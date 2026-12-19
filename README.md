# Hayase

[日本語](README_ja.md) · [Configuration](CONFIGURATION.md) · [Changelog](CHANGELOG.md)

Hayase is an experimental Rust inference engine for Linux (x86_64 and aarch64).

| GPU | Primary model | Memory | Build |
|---|---|---|---|
| Radeon AI PRO R9700 | DeepSeek V4.1 Flash 1214 · [UD-IQ2_XXS](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/tree/main/UD-IQ2_XXS) | 32 GB VRAM + 128 GB RAM | HIP / ROCm 10.1.0 |
| NVIDIA GB10 | [NemoChonk Nano 95B A7B Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) · BF16/MXFP4 | 128 GB unified | CUDA 13 |

## R9700 benchmark

| 32K prefill | First prediction at 32K | Six-turn streaming | Mean KL |
|---:|---:|---:|---:|
| 1,001 tok/s | 32.75 s | 30.46 tok/s | 0.0726 nats |

Ryzen 5 7500F, one NVMe SSD, UD-IQ2_XXS, [Default](configs/r9700.toml), DSpark and a local expert frequency map (0.25% cutoff). Refusal suppression was off. The map is not bundled.

- **Prefill** is measured across ten 32,768-token prompts with no KV reuse. Hayase skips some upper-layer computation on long prompts.
- **Streaming** excludes the wait for each first token and covers two runs of a six-turn synthetic chat and coding session with prefix reuse and 1,920 output tokens per run. Including the initial wait on each turn gives 20.12 tok/s.
- **KL** compares full-vocabulary probabilities against [Anemone](https://huggingface.co/datasets/anoane/anemone-ds41f1214-golden) at 2,080 teacher-forced positions across 18 prompts.

## GB10 quick benchmark (NemoChonk)

| 32K prefill | First prediction at 32K | Six-turn decode |
|---:|---:|---:|
| 283.0 tok/s | 115.78 s | 45.43 tok/s |

Official BF16/MXFP4 weights, greedy decoding, MTP depth 2, CUDA Graphs enabled, refusal suppression disabled. These engine timings exclude model loading and HTTP.

- **Prefill** covers [ten synthetic prompts](tools/nc_pp32.py) of 32,768 tokens each at low reasoning effort. Hayase runs all layers without KV reuse.
- **Decode** covers two runs of a [six-turn chat and coding session](tools/nc_session_tasks.py) at high reasoning effort, with 1,920 output tokens per run. It excludes the wait for each turn’s first token. The initial 4,091-token prompt took about 14.8 seconds to first prediction.

NemoChonk optimizations target **bit-exact results** against the original Hayase implementation. Weight compression is lossless. Full-vocabulary logits matched the reference bit for bit at 32 fixed input positions. In a separate six-turn test, all 1,920 generated token IDs matched with and without MTP.

## Run NemoChonk on GB10

Place the official checkpoint shards and `tekken.json` in the same directory.

```sh
cargo build --locked --release --no-default-features --features nc-server --bin hayase-server --target-dir target
export HAYASE_API_KEY="$(openssl rand -hex 32)"
./target/release/hayase-server --nc /path/to/NemoChonk --graph --mtp 2
```

NemoChonk serves `hayase-nemochonk-nano-95b-a7b` at `127.0.0.1:8091/v1`. It handles one text request at a time with a combined limit of 32,768 tokens.

For optional refusal suppression, [download the edit file (about 1 MB)](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored/resolve/main/abliteration_edit.safetensors) and add `--uncensor /path/to/abliteration_edit.safetensors` at startup.

NemoChonk chat defaults to greedy decoding. For sampling, try `{"temperature":0.8,"top_p":0.95,"seed":42}`. Zero temperature picks the highest score. A truncation filter alone defaults to unit temperature. Other supported fields include `top_k`, `min_p`, `repetition_penalty`, `frequency_penalty`, `presence_penalty`.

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

For optional refusal suppression with DeepSeek Flash 1214, use the bundled vector by adding `--uncensor assets/abl/v41-1214-mrfakename.abl` at startup.

Check `GET /health` at `http://127.0.0.1:8091`. Use `HAYASE_API_KEY` as the bearer token for `/v1/models` and `/v1/chat/completions`. Thinking is on by default.

See the [configuration guide](CONFIGURATION.md) for Quality presets, sampling, tools, images and refusal suppression.

## License

Hayase draws on [Abyss](https://github.com/zephel01/Abyss) and [Strata-DS](https://github.com/Jackwwg83/Strata-DS) for inference design and performance optimizations.

Hayase is licensed under the MIT License. The bundled ggml codebooks and refusal suppression vector retain their own copyright and license notices. [Hayase license](LICENSE) · [ggml license](gpu/LICENSE.ggml) · [Vector license](assets/abl/LICENSE) · [Strata-DS](src/models/deepseek41/strata/LICENSE)
