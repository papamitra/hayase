# Hayase

[日本語](README_ja.md) · [Changelog](CHANGELOG.md)

Hayase is an experimental Rust inference engine for Linux (x86_64 and aarch64). It serves local models through an OpenAI-compatible API.

| GPU | Supported models | Memory | Toolkit |
|---|---|---|---|
| Radeon AI PRO R9700 | DeepSeek V4.1 Flash 1214, Mistral 5 Nano | 32 GB VRAM + 128 GB RAM | ROCm 10.1.0 with `hipcc` for gfx1201 |
| NVIDIA GB10 | Mistral 5 Nano, Muse-Glimmer 1.5 30B | 128 GB unified | CUDA 13, plus cuBLAS for Muse |

## Quick start

Install Rust, OpenSSL and the GPU toolkit listed above. From the repository root, generate an API key and save the displayed value for your client.

```sh
export HAYASE_API_KEY="$(openssl rand -hex 32)"
printf '%s\n' "$HAYASE_API_KEY"
```

In the same terminal, run the command for your model and GPU. Replace `/path/to/...` with your local paths. Cargo builds the server on the first run.

### DeepSeek V4.1 Flash 1214 (R9700)

Keep these files together under their original names and start the server with the first shard.

- All six [UD-IQ2_XXS](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/tree/main/UD-IQ2_XXS) shards
- The official [tokenizer](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/tokenizer.json) (`tokenizer.json`)
- `DeepSeek-V4.1-Flash-1214-DSpark-draft-Q2K-Q4K.gguf` from [Lucebox](https://huggingface.co/Lucebox/DeepSeek-V4.1-Flash-1214-ROCMFP-GGUF/blob/8b218357ba980f6f20a235683ab4084b402a58a3/DeepSeek-V4.1-Flash-1214-DSpark-draft-Q2K-Q4K.gguf)

```sh
cargo run --locked --release --features hip,deepseek-recipe --bin hayase-server -- \
  --model /path/to/DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-00006.gguf
```

### Mistral 5 Nano

Place the official [Mistral 5 Nano](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) checkpoint shards (BF16/MXFP4), `params.json` and `tekken.json` in the same directory.

#### R9700

```sh
cargo run --locked --release --features nc-hip-server --bin hayase-server -- \
  --nc /path/to/model
```

#### GB10

```sh
cargo run --locked --release --features nc-server --bin hayase-server -- \
  --nc /path/to/model
```

### Muse-Glimmer 1.5 30B (GB10)

Download the official [Muse-Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) NVFP4 model including `chat_template.jinja`. Download the [DFlash-2 assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant) into the `assistant` subdirectory of the model directory.

```sh
cargo run --locked --release --features muse-server --bin hayase-server -- \
  --muse /path/to/Muse-Glimmer-1.5-30B-NVFP4
```

## Connect a client

Configure your OpenAI-compatible client with the following base URL and model ID. Use the value of `HAYASE_API_KEY` generated before startup as the API key.

| Model | Base URL | Model ID |
|---|---|---|
| DeepSeek V4.1 Flash 1214 | `http://127.0.0.1:8091/v1` | `hayase-deepseek-v4.1-flash-1214` |
| Mistral 5 Nano | `http://127.0.0.1:8091/v1` | `hayase-nemochonk-nano-95b-a7b` |
| Muse-Glimmer 1.5 30B | `http://127.0.0.1:8092/v1` | `Muse-Glimmer-1.5-30B-NVFP4` |

### Codex CLI

For Codex CLI 0.180.0, save this Mistral 5 Nano example as `~/.codex/hayase.config.toml`. Run `codex -p hayase` with `HAYASE_API_KEY` set. For other models, change `model` and `base_url` to match the table above.

```toml
model = "hayase-nemochonk-nano-95b-a7b"
model_provider = "hayase"
web_search = "disabled"

[model_providers.hayase]
name = "Hayase"
base_url = "http://127.0.0.1:8091/v1"
env_key = "HAYASE_API_KEY"
wire_api = "responses"
```

`POST /v1/responses` is stateless. Send the full history with `store=false` and run tools on the client. Hayase does not support `previous_response_id` or hosted web search. For search, configure a search MCP server in Codex.

## Benchmarks

| GPU and model | Prefill length | Prefill | Decode | Mean KL |
|---|---:|---:|---:|---:|
| R9700 · DeepSeek V4.1 Flash 1214 (UD-IQ2_XXS) | 32K | 1,027.50 tok/s | 34.40 tok/s | [0.0667 nats](https://huggingface.co/datasets/anoane/anemone-ds41f1214-golden) |
| R9700 · DeepSeek V4.1 Flash 1214 (UD-IQ1_S) | 32K | 1,151.43 tok/s | 44.68 tok/s | 0.1545 nats |
| R9700 · DeepSeek V4.1 Flash 1214 (GSQ-1.75, default) | 32K | 1,257.16 tok/s | 45.11 tok/s | 0.2104 nats |
| R9700 · Mistral 5 Nano | 32K | 2,096.50 tok/s | 89.10 tok/s | 0.004552 nats[^nc-kl] |
| GB10 · Mistral 5 Nano | 32K | 1,311.92 tok/s | 69.82 tok/s | — |
| GB10 · Muse-Glimmer 1.5 30B (NVFP4) | 32K | 1,050.9 tok/s | 50.63 tok/s | 0.000523 nats |

Results use the default inference settings for each model and checkpoint. Prefill uses fresh prompts. Decode excludes time to first token. KL references differ across models.

[^nc-kl]: For Mistral 5 Nano on R9700, mean KL measures the effect of additional quantization relative to Hayase with that quantization disabled. The top-ranked token matched at 251 of 256 positions across four synthetic prompts (64 positions each). DeepSeek uses a different reference and evaluation set, so the KL values are not directly comparable.

[Model settings and benchmark methodology](SETTINGS.md)

## License

Hayase is licensed under the MIT License. The bundled ggml codebooks and refusal suppression vector retain their own copyright and license notices. [Hayase license](LICENSE) · [ggml license](gpu/LICENSE.ggml) · [Vector license](assets/abl/LICENSE) · [Strata-DS](src/models/deepseek41/strata/LICENSE)
