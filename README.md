# Hayase

[日本語](README_ja.md) · [Changelog](CHANGELOG.md)

Hayase is an experimental Rust inference engine for Linux (x86_64 and aarch64).

| GPU | Primary model | Memory | Build |
|---|---|---|---|
| Radeon AI PRO R9700 | DeepSeek V4.1 Flash 1214 · [UD-IQ2_XXS](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/tree/main/UD-IQ2_XXS) | 32 GB VRAM + 128 GB RAM | HIP / ROCm 10.1.0 |
| NVIDIA GB10 | [Mistral 5 Nano](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) · BF16/MXFP4 | 128 GB unified | CUDA 13 |

## Benchmarks

| GPU and model | 32K prefill | Decode | Mean KL |
|---|---:|---:|---:|
| R9700 · DeepSeek V4.1 Flash 1214 | 1,001 tok/s | 30.46 tok/s | [0.0726 nats](https://huggingface.co/datasets/anoane/anemone-ds41f1214-golden) |
| GB10 · Mistral 5 Nano | 608.3 tok/s | 45.26 tok/s | — |

**Hayase preserves the original precision of Mistral 5 Nano’s weights without further quantization.**

Prefill measures 32,768-token prompts without prefix reuse. Decode excludes the wait for the first token of each response.

Refusal suppression was off on both systems. R9700 used an external expert frequency map. GB10 used greedy decoding.

## Run Mistral 5 Nano on GB10

Place the official checkpoint shards and `tekken.json` in the same directory.

```sh
cargo build --locked --release --features nc-server --bin hayase-server --target-dir target
export HAYASE_API_KEY="$(openssl rand -hex 32)"
./target/release/hayase-server --nc /path/to/model --graph --mtp 2
```

Mistral 5 Nano serves `hayase-nemochonk-nano-95b-a7b` at `127.0.0.1:8091/v1`. It handles one text request at a time with a combined input and output limit of 262,144 tokens. It can reuse matching system instructions, tool definitions and recent prompts across chats while the server is running.

For optional refusal suppression, [download the edit file (about 1 MB)](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored/resolve/main/abliteration_edit.safetensors) and add `--uncensor /path/to/abliteration_edit.safetensors` at startup.

Mistral 5 Nano chat defaults to greedy decoding. For sampling, try `{"temperature":0.8,"top_p":0.95,"seed":42}`. Zero temperature picks the highest score. A truncation filter alone defaults to unit temperature. Other supported fields include `top_k`, `min_p`, `repetition_penalty`, `frequency_penalty`, `presence_penalty`.

## Run Muse-Glimmer on GB10

```sh
cargo build --locked --release --features muse-server --bin hayase-server --target-dir target
export HAYASE_API_KEY="$(openssl rand -hex 32)"
./target/release/hayase-server --muse /path/to/Muse-Glimmer-1.5-30B-NVFP4
```

Use model `Muse-Glimmer-1.5-30B-NVFP4` at `http://127.0.0.1:8092/v1`. Both `/chat/completions` and `/completions` use bearer authentication. Chat requires the official `chat_template.jinja`. Input and output share an 8,192-token limit. Pass functions in `tools` and return their results as `tool` messages with a matching `tool_call_id`.

Include images in the user's `content` array as `{"type":"image_url","image_url":{"url":"data:image/png;base64,..."}}`. Multiple PNG and JPEG data URLs are supported, up to 4,096 image tokens per image and 16 MiB per request. Remote URLs and video are unsupported. Requests with images skip prefix reuse.

Decoding defaults to greedy. To enable DFlash-2, set `HAYASE_MUSE_ASSISTANT` to the assistant directory before launch. Sampling uses the main model alone. Chat accepts `low`, `medium`, `high` or `xhigh` (default) for `reasoning_effort`. Responses separate `reasoning_content` from `content`.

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

For optional refusal suppression with DeepSeek Flash 1214, use the bundled vector by adding `--uncensor assets/abl/v41-1214-mrfakename.abl` at startup.

Check `GET /health` at `http://127.0.0.1:8091`. Use `HAYASE_API_KEY` as the bearer token for `/v1/models` and `/v1/chat/completions`. Thinking is on by default.

## License

Hayase draws on [Abyss](https://github.com/zephel01/Abyss) and [Strata-DS](https://github.com/Jackwwg83/Strata-DS) for inference design and performance optimizations.

Hayase is licensed under the MIT License. The bundled ggml codebooks and refusal suppression vector retain their own copyright and license notices. [Hayase license](LICENSE) · [ggml license](gpu/LICENSE.ggml) · [Vector license](assets/abl/LICENSE) · [Strata-DS](src/models/deepseek41/strata/LICENSE)
