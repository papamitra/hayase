# Hayase

[日本語](README_ja.md) · [Changelog](CHANGELOG.md)

Hayase is an experimental Rust inference engine for Linux (x86_64 and aarch64).

| GPU | Primary model | Memory | Build |
|---|---|---|---|
| Radeon AI PRO R9700 | DeepSeek V4.1 Flash 1214 · [UD-IQ2_XXS](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/tree/main/UD-IQ2_XXS) / UD-IQ1_S / [GSQ-1.75](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF) | 32 GB VRAM + 128 GB RAM | HIP / ROCm 10.1.0 |
| Radeon AI PRO R9700 | [Mistral 5 Nano](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) · BF16/MXFP4 | 32 GB VRAM + 128 GB RAM | HIP / ROCm 10.1.0 |
| NVIDIA GB10 | [Mistral 5 Nano](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) · BF16/MXFP4 | 128 GB unified | CUDA 13 |
| NVIDIA GB10 | [Muse-Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) · NVFP4 / Q8_0 | 128 GB unified | CUDA 13 + cuBLAS |

## Benchmarks

| GPU and model | Prefill length | Prefill | Decode | Mean KL |
|---|---:|---:|---:|---:|
| R9700 · DeepSeek V4.1 Flash 1214 (UD-IQ2_XXS) | 32K | 1,027.50 tok/s | 34.40 tok/s | [0.0667 nats](https://huggingface.co/datasets/anoane/anemone-ds41f1214-golden) |
| R9700 · DeepSeek V4.1 Flash 1214 (UD-IQ1_S) | 32K | 1,151.43 tok/s | 44.68 tok/s | 0.1545 nats |
| R9700 · DeepSeek V4.1 Flash 1214 (GSQ-1.75, default) | 32K | 1,257.16 tok/s | 45.11 tok/s | 0.2104 nats |
| R9700 · Mistral 5 Nano | 32K | 2,114.54 tok/s | 92.80 tok/s | 0.004552 nats[^nc-kl] |
| GB10 · Mistral 5 Nano | 32K | 1,286.7 tok/s | 69.98 tok/s | — |
| GB10 · Muse-Glimmer 1.5 30B (NVFP4) | 32K | 1,050.9 tok/s | 50.63 tok/s | 0.000523 nats |

[^nc-kl]: For Mistral 5 Nano on R9700, mean KL measures the effect of additional quantization relative to Hayase with that quantization disabled. The top-ranked token matched at 251 of 256 positions across four synthetic prompts (64 positions each). DeepSeek uses a different reference and evaluation set, so the KL values are not directly comparable.

On GB10, Mistral 5 Nano defaults to BF16 for prompt processing and lower-bit copies of selected weights for generation. These settings can change the output.

On R9700, Mistral 5 Nano used the official checkpoint, HIP graphs, greedy decoding and MTP depth 2. Prefill covers ten independent 32,768-token prompts with a 32K context. Decode covers two six-turn runs of 1,920 tokens each with a 9,216-token context. Larger contexts leave less VRAM for experts.

Prefill uses fresh prompts. Decode excludes the wait for each first token. Muse-Glimmer decode uses DFlash-2 over two synthetic conversations of 1,920 generated tokens each.

Muse-Glimmer KL compares Transformers 5.17.0 (official NVFP4 weights unpacked to BF16) to Hayase over the full vocabulary at 512 positions across four short synthetic inputs. The reference and inputs differ from DeepSeek’s, so the KL values are not directly comparable.

All R9700 DeepSeek runs used the `builtin:hayase-1214` expert frequency map and the 1214 Q2K-Q4K DSpark draft. UD-IQ2_XXS used `configs/r9700.toml` and GSQ-1.75 used `configs/r9700-gsq.toml`. UD-IQ1_S was measured on a prototype with the same settings as `configs/r9700-ud-iq1-s.toml`. Mean KL covers 2,080 positions across 18 `adopt` prompts for each model.

Refusal suppression was off on both systems. GB10 used greedy decoding.

## Run Mistral 5 Nano

Place the official checkpoint shards and `tekken.json` in the same directory.

### R9700

```sh
export HAYASE_API_KEY="$(openssl rand -hex 32)"
cargo run --locked --release --features nc-hip-server --bin hayase-server -- --nc /path/to/model --graph --mtp 2
```

Use `hipcc` for gfx1201. To start the executable directly, place `libnc_hip.so` from the same build next to it. The loader converts selected weights to Q4 and Q8 in memory. The checkpoint files stay unchanged. These conversions can change the output. See [R9700 precision settings](tools/expert-profile/README.md#fixed-matrices-on-r9700).

### GB10

```sh
cargo build --locked --release --features nc-server --bin hayase-server --target-dir target
export HAYASE_API_KEY="$(openssl rand -hex 32)"
./target/release/hayase-server --nc /path/to/model --graph --mtp 2
```

GB10 enables two optimizations by default. Both can affect the generated text. To disable either one, run the corresponding command before starting `hayase-server` in the example above.

| Default behavior | Command to disable |
|---|---|
| Prefill uses Tensor Cores for some BF16 matrix multiplications. | `export HAYASE_NC_TENSOR_PREFILL=0` |
| Decode uses lower-bit copies of selected weights. Disabling these copies saves about 2.1 GiB of memory. | `export HAYASE_NC_LOW_BIT_DECODE=0` |

### Chat API on both GPUs

Mistral 5 Nano serves `hayase-nemochonk-nano-95b-a7b` at `127.0.0.1:8091/v1`. It handles one text request at a time with a combined input and output limit of 262,144 tokens. It can reuse matching system instructions, tool definitions and recent prompts across chats while the server is running.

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

Hayase prefers [Unsloth Q8_0](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) for text when `Muse-Glimmer-1.5-30B-Q8_0.gguf` is in the official directory. Set `HAYASE_MUSE_Q8_0` to a different file path or to `off` to force NVFP4. Keep the official directory as the `--muse` argument for vision and tokenization. The API reports `Muse-Glimmer-1.5-30B-Q8_0` and also accepts the original model ID in requests.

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

For UD-IQ1_S, pass the path to `DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00001-of-00005.gguf` as `--model` above. With that filename, `--config auto` selects `configs/r9700-ud-iq1-s.toml` to keep all experts in VRAM and RAM. If memory is insufficient, use `--config configs/r9700.toml`.

### Run GSQ-1.75 on R9700

Place all five [ISTA-DASLab GSQ-RCO IQ1_M](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF) shards (GSQ-1.75) and the separate IQ4_NL Engram file in one directory. After the build and exports above, run the following command. Pass the first shard to `--model` and the Engram file to `--ple` (`paths.ple` in TOML).

```sh
GSQ=/path/to/gsq
./target/release/hayase-server --config auto \
  --model "$GSQ/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-00001-of-00005.gguf" \
  --ple "$GSQ/DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf" \
  --stream-json /path/to/tokenizer.json \
  --dspark /path/to/dspark.gguf
```

For `--dspark`, use the 1214 Q2K-Q4K draft or the accompanying `dspark-DeepSeek-V4.1-Flash-1214-MXFP4.gguf`. The MXFP4 draft uses more memory. On the R9700, add `--vram-cache-mib 21824 --host-expert-cache-mib 100800 --dspark-host-cache-mib 6900` to shift memory from the target to the drafter.

The GSQ benchmark used Unsloth’s 1214 Q2K-Q4K DSpark draft. We measured ten 32K prompts and two six-turn synthetic conversations (1,920 generated tokens each), restarting the server between conversations. Mean KL covers 2,080 positions across 18 `adopt` prompts. It does not measure long-context accuracy.

- `--config auto` selects `configs/r9700-gsq.toml` when the first shard has the filename shown above. If you rename it, pass `--config configs/r9700-gsq.toml` explicitly. This preset uses standard placement, a DSpark threshold of 0.30 and up to five host routes during verification.
- `configs/r9700-gsq-resident.toml` keeps all main-model experts in VRAM and RAM. Each layer reserves up to 32 replaceable VRAM slots. If startup fails because the experts do not fit, lower `--resident-exchange-slots` (1–384) or switch to the default GSQ preset. DSpark uses a confidence threshold of 0.30 and keeps up to four host routes during verification.

Both GSQ presets use wider integer dot products and WMMA attention scores. For prompt batches of at least 512 tokens, they may skip up to three of six routes per token. This can change generated text. Use `--config configs/r9700.toml` to restore the previous `auto` behavior with all six routes in computed prompt layers. DSpark verification can still skip routes.

## License

Hayase is licensed under the MIT License. The bundled ggml codebooks and refusal suppression vector retain their own copyright and license notices. [Hayase license](LICENSE) · [ggml license](gpu/LICENSE.ggml) · [Vector license](assets/abl/LICENSE) · [Strata-DS](src/models/deepseek41/strata/LICENSE)
