# Hayase

[日本語](README_ja.md) · [Configuration](CONFIGURATION.md) · [Changelog](CHANGELOG.md)

Hayase is an experimental Rust inference engine for Linux (x86_64 and aarch64).

| GPU | Tested model | Memory | Build |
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

## GB10 quick benchmark

**45.21–45.66 tok/s** across two synthetic six-turn sessions with the official NC weights. Each run generated 1,920 tokens, starting with a 4,091-token prompt. This engine benchmark excludes HTTP and the wait for each turn’s first token. The first turn took about 26 seconds to first prediction after model loading.

Weight compression is **lossless**. Hayase restores the original BF16 weight and MXFP4 scale bits. With greedy decoding, high reasoning effort, MTP depth 2, CUDA Graphs and refusal suppression disabled, all 1,920 output tokens matched Hayase without speculation.

## Run NC on GB10

Place the official checkpoint shards and `tekken.json` in the same directory.

```sh
cargo build --locked --release --no-default-features --features nc-server --bin hayase --target-dir target
export HAYASE_API_KEY="$(openssl rand -hex 32)"
./target/release/hayase --nc /path/to/NC --serve --graph --mtp 2
```

NC serves `hayase-nemochonk-nano-95b-a7b` at `127.0.0.1:8091/v1`. It handles one text request at a time with a combined limit of 32,768 tokens. For optional refusal suppression, add `--uncensor /path/to/abliteration_edit.safetensors` with a separately supplied edit file.

NC chat defaults to greedy decoding. For sampling, try `{"temperature":0.8,"top_p":0.95,"seed":42}`. Zero temperature picks the highest score. A truncation filter alone defaults to unit temperature. Other supported fields include `top_k`, `min_p`, `repetition_penalty`, `frequency_penalty`, `presence_penalty`.

## Start the DeepSeek OpenAI-compatible server on R9700

Install Rust and the GPU toolkit. Download all GGUF shards to one directory, the official [tokenizer](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/tokenizer.json) and the matching DSpark weights. Run from the repository root with your file paths.

```sh
cargo build --locked --release --features hip,deepseek-recipe --target-dir target

export HAYASE_MODEL_ID=hayase-deepseek-v4.1-flash-1214
export HAYASE_API_KEY="$(openssl rand -hex 32)"
export HAYASE_CHAT_BACKEND=recipe
./target/release/hayase-server --config auto \
  --model /path/to/first-shard.gguf \
  --stream-json /path/to/tokenizer.json \
  --dspark /path/to/dspark.gguf
```

Check `GET /health` at `http://127.0.0.1:8091`. Use `HAYASE_API_KEY` as the bearer token for `/v1/models` and `/v1/chat/completions`. Thinking is on by default.

See the [configuration guide](CONFIGURATION.md) for Quality presets, sampling, tools, images and refusal suppression.

## License

Hayase draws on [Abyss](https://github.com/zephel01/Abyss) and [Strata-DS](https://github.com/Jackwwg83/Strata-DS) for inference design and performance optimizations.

Hayase is licensed under the MIT License. The bundled ggml codebooks and refusal suppression vector retain their own copyright and license notices. [Hayase license](LICENSE) · [ggml license](gpu/LICENSE.ggml) · [Vector license](assets/abl/LICENSE) · [Strata-DS](src/models/deepseek41/strata/LICENSE)
