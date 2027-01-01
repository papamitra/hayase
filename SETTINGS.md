# Model settings and benchmark methodology

[README](README.md)

## Server diagnostics

Set `HAYASE_REQUEST_METRICS` to a writable file path before starting the server. Create the parent directory first. The server appends one JSON line per request without prompt or response text.

`queue_ms` measures queue time and `prepare_ms` measures input preparation. For DeepSeek, `prefill_ms` covers input processing up to the first generated token and `decode_ms` covers subsequent generation. Interrupted requests report partial timings. `cached_tokens` counts tokens reused from the KV cache within `prompt_tokens`. Check `result` and `phase` even after HTTP 200 because a stream can still be interrupted.

## Mistral 5 Nano settings

The server enables graphs and MTP depth 2 by default. Use `--no-graph` to disable graphs or `--mtp 0` to disable MTP.

### R9700

Use `hipcc` for gfx1201. To start the executable directly, place `libnc_hip.so` from the same build next to it. The loader converts selected weights to Q4 and Q8 in memory. The checkpoint files stay unchanged. These conversions can change the output. See [R9700 precision settings](tools/expert-profile/README.md#fixed-matrices-on-r9700).

### GB10

GB10 enables two optimizations by default. Both can affect the generated text. To disable either one, run the corresponding command before starting `hayase-server` in the README example.

| Default behavior | Command to disable |
|---|---|
| Prefill uses Tensor Cores for some BF16 matrix multiplications. | `export HAYASE_NC_TENSOR_PREFILL=0` |
| Decode uses lower-bit copies of selected weights. Disabling these copies saves about 2.1 GiB of memory. | `export HAYASE_NC_LOW_BIT_DECODE=0` |

To try cuBLASLt for long prompts, replace `--features nc-server` with `--features nc-cublaslt` in the GB10 launch command. This build requires CUDA 13 with cuBLASLt. Hayase uses it for selected BF16 projections in batches over 2,048 tokens. If Tensor Core prefill is disabled or the required algorithms are unavailable, Hayase uses the original kernels. Rounding can vary with the library version.

### Chat API on both GPUs

Mistral 5 Nano serves `hayase-nemochonk-nano-95b-a7b` at `127.0.0.1:8091/v1`. It handles one request at a time with a combined input and output limit of 262,144 tokens. It can reuse matching system instructions, tool definitions and recent prompts across chats while the server is running.

In the user message’s `content` array, use `{"type":"image_url","image_url":{"url":"data:image/png;base64,..."}}` for Chat Completions or `{"type":"input_image","image_url":"data:image/png;base64,..."}` for Responses. Other supported types are `image/jpeg`, `image/webp` and `image/gif`. Only the first frame is used for animated images. Remote URLs are unsupported. Each request, including chat history, can contain up to 16 images within a 16 MiB body. GB10 supports up to 48,400 image tokens (16 × 3,025). R9700 supports up to 8,192. Prompts containing images bypass prefix caching.

For optional refusal suppression, [download the edit file (about 1 MB)](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored/resolve/main/abliteration_edit.safetensors) and add `--uncensor /path/to/abliteration_edit.safetensors` at startup.

Mistral 5 Nano chat defaults to greedy decoding. For sampling, try `{"temperature":0.8,"top_p":0.95,"seed":42}`. Zero temperature picks the highest score. A truncation filter alone defaults to unit temperature. Other supported fields include `top_k`, `min_p`, `repetition_penalty`, `frequency_penalty`, `presence_penalty`.

## Muse-Glimmer settings on GB10

The server loads DFlash-2 from the model’s `assistant` subdirectory. If the directory is absent, the main model runs alone. Set `HAYASE_MUSE_ASSISTANT` to a different directory or to `off` to disable the assistant.

Point an OpenAI-compatible client at `http://127.0.0.1:8092/v1` with model `Muse-Glimmer-1.5-30B-NVFP4` and the key in `HAYASE_API_KEY`. Input and output share a 262,144-token limit. Images can occupy up to 8,192 tokens in total. Chat requires the official `chat_template.jinja`.

Hayase prefers [Unsloth Q8_0](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) for text when `Muse-Glimmer-1.5-30B-Q8_0.gguf` is in the official directory. Set `HAYASE_MUSE_Q8_0` to a different file path or to `off` to force NVFP4. Keep the official directory as the `--muse` argument for vision and tokenization. The API reports `Muse-Glimmer-1.5-30B-Q8_0` and also accepts the original model ID in requests.

Decoding defaults to greedy. Sampling uses the main model alone. Chat supports function calling via `tools` and inline PNG and JPEG data URLs via `image_url`. Set `reasoning_effort` to `low`, `medium`, `high` or `xhigh` (default).

For optional refusal suppression, download the [Muse-Glimmer edit (5.6 MB)](https://huggingface.co/mrfakename/Muse-Glimmer-1.5-30B-abliterated/resolve/main/abliteration-edit.npz) and append `--uncensor /path/to/abliteration-edit.npz` at launch. It is off by default.

## DeepSeek settings on R9700

On R9700, the server recognizes the published first shard names for UD-IQ2_XXS, UD-IQ1_S and GSQ-1.75 and selects the preset and 1214 model ID automatically. Without `--config`, the server looks beside the shards for `tokenizer.json`, the Q2K-Q4K DSpark draft and the GSQ Engram file. It also checks the `extra` subdirectory for DSpark. Explicit paths take precedence. Set the preset and model ID explicitly if you rename the shards.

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

### DeepSeek API

These options apply to the official recipe. Use the server and GPU library from the same build.

- Chat Completions accepts a `stop` string or up to 64 strings of 1–1024 bytes each. Generation stops before the first match in answer text. Reasoning and tool arguments are excluded. Usage includes tokens computed to detect the stop.
- Set `logit_bias` to a map of token IDs to additive values from −100 to 100. Use `"thinking":{"type":"disabled"}` to disable thinking. The `xhigh` reasoning effort maps to `max`.
- Use `"tool_choice":"required"` or select a function with `"tool_choice":{"type":"function","function":{"name":"lookup"}}`. Responses uses `{"type":"function","name":"lookup"}`. Forced calls disable thinking and reject an explicit request to enable it with HTTP 400. With `parallel_tool_calls` set to `false`, only the first call is returned.
- Specify `json_object` or `json_schema` in Chat Completions `response_format` or Responses `text.format`. Validation runs after generation. Even streaming requests receive the answer in one chunk after validation. Invalid output returns an error. If the output limit interrupts JSON, the server reports the limit and withholds the incomplete text.
- Send a Responses request to `POST /v1/responses/input_tokens` to count tokens after template rendering without generating an answer. Generation returns HTTP 400 with `context_length_exceeded` when the input reaches the context limit.
- Responses is stateless. Send the full history each time. Automatic compaction, multiple candidates and token log probabilities are unsupported.

### GSQ-1.75 on R9700 (Obsolete)

The following instructions are for existing installations. GSQ-1.75 is no longer maintained or benchmarked.

Place all five [ISTA-DASLab GSQ-RCO IQ1_M](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF) shards (GSQ-1.75) and the separate IQ4_NL Engram file in one directory. After the build and exports above, run the following command. Pass the first shard to `--model` and the Engram file to `--ple` (`paths.ple` in TOML).

```sh
GSQ=/path/to/gsq
./target/release/hayase-server --config auto \
  --model "$GSQ/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-00001-of-00005.gguf" \
  --ple "$GSQ/DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf" \
  --stream-json /path/to/tokenizer.json \
  --dspark /path/to/dspark.gguf
```

To use Unsloth’s Q8_0 draft, pass the path to [`dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf`](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/blob/main/dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf) with `--dspark`. Its Q8_0 projections and MXFP4 routed experts require more memory than the default Q2K-Q4K draft.

`--dspark` also accepts the 1214 Q2K-Q4K draft and `dspark-DeepSeek-V4.1-Flash-1214-MXFP4.gguf`. The MXFP4 draft uses more memory. On the R9700, add `--vram-cache-mib 21824 --host-expert-cache-mib 100800 --dspark-host-cache-mib 6900` to shift memory from the target to the drafter.

- `--config auto` selects `configs/r9700-gsq.toml` when the first shard has the filename shown above. If you rename it, pass `--config configs/r9700-gsq.toml` explicitly. This preset uses standard placement, a DSpark threshold of 0.30 and up to five host routes during verification.
- `configs/r9700-gsq-resident.toml` keeps all main-model experts in VRAM and RAM. Each layer reserves up to 32 replaceable VRAM slots. If startup fails because the experts do not fit, lower `--resident-exchange-slots` (1–384) or switch to the default GSQ preset. DSpark uses a confidence threshold of 0.30 and keeps up to four host routes during verification.

Both GSQ presets use wider integer dot products and WMMA attention scores. For prompt batches of at least 512 tokens, they may skip up to three of six routes per token. This can change generated text. Use `--config configs/r9700.toml` to restore the previous `auto` behavior with all six routes in computed prompt layers. DSpark verification can still skip routes.

## DeepSeek V4.1 Flash 1214 UD-IQ1_S on GB10

Build the optional DeepSeek backend and select the preset explicitly. Specify the first GGUF shard, the official `tokenizer.json` and the Q2K-Q4K DSpark draft for 1214.

```sh
cargo build --locked --release --features cuda,deepseek-recipe --bin hayase-server
export HAYASE_API_KEY="$(openssl rand -hex 32)"
export HAYASE_CHAT_BACKEND=recipe
export HAYASE_MODEL_ID=hayase-deepseek-v4.1-flash-1214
./target/release/hayase-server --config configs/gb10-ud-iq1-s.toml \
  --model /path/to/first-shard.gguf \
  --stream-json /path/to/tokenizer.json \
  --dspark /path/to/dspark.gguf
```

This preset enables `cache.resident_experts_only` and `cache.compact_cold_experts`. Hayase keeps all 15,360 target experts in memory and uses the router's original coefficients for all six choices in each active layer. For less frequently used experts, Hayase keeps one eighth or one quarter of the neurons in groups of eight. The other neurons contribute zero. This can change the output. The GGUF files stay intact.

At startup, Hayase chooses which experts to compress using the available memory and a [UD-IQ1_S profile](tools/expert-profile/README.md#gb10-placement-for-flash-1214-ud-iq1_s) based on the sum of router weights measured on public data. It stops if it cannot keep at least 80% of the target experts and all DSpark experts unmodified. After loading the weights, Hayase asks Linux to suppress readahead on the target GGUF files. Engram and token embeddings still use the SSD.

- Set `cache.compact_cold_experts = false` to load the highest-ranked experts and skip those that do not fit. This requires space for at least six target experts per layer and 80% of the total.
- Also set `cache.resident_experts_only = false` to allow expert reads from SSD after startup. In this mode, setting `gpu.split_q6_attention = false` avoids a separate copy of about 2.4 GiB.

Add `--expert-io-stats` to log the resident counts, counts by fraction of neurons retained, and bytes read during prefill and decode to stderr. The counts for target experts, draft experts, Engram and token embeddings measure logical requests to GGUF files. Process-wide storage reads are reported separately.

Divide `nonresident_weight` by `route_weight` to find the fraction of selected router weight outside the target cache. `routed_rows` counts token and layer pairs. `first_nonresident_rows` counts pairs where the first choice was absent and `all_nonresident_rows` counts pairs where every choice was absent. Decode includes speculative verification.

## Benchmark methodology

Prefill uses fresh prompts. Decode excludes the wait for each first token. Muse-Glimmer decode uses DFlash-2 over two synthetic conversations of 1,920 generated tokens each.

Refusal suppression was off on both systems. GB10 used greedy decoding.

### Mistral 5 Nano

On GB10, Mistral 5 Nano defaults to BF16 for prompt processing and lower-bit copies of selected weights for generation. These settings can change the output.

Both GPUs used the official checkpoint and the server’s 262,144-token context limit with graphs, MTP depth 2 and greedy decoding. Prefill covers ten independent 32,768-token prompts after warmup. Decode covers two six-turn synthetic conversations of 1,920 generated tokens each.

For Mistral 5 Nano on R9700, mean KL measures the effect of additional quantization relative to Hayase with that quantization disabled. The top-ranked token matched at 251 of 256 positions across four synthetic prompts (64 positions each). DeepSeek uses a different reference and evaluation set, so the KL values are not directly comparable.

### Muse-Glimmer

Muse-Glimmer KL compares Transformers 5.17.0 (official NVFP4 weights unpacked to BF16) to Hayase over the full vocabulary at 512 positions across four short synthetic inputs. The reference and inputs differ from DeepSeek’s, so the KL values are not directly comparable.

### DeepSeek

On R9700, UD-IQ2_XXS uses `configs/r9700.toml` and UD-IQ1_S uses `configs/r9700-ud-iq1-s.toml`. Both use the built-in `builtin:hayase-1214` expert frequency table and Lucebox’s Q2K-Q4K DSpark draft for 1214.

We measured prefill on ten 32,768-token prompts after warm-up. For decode, we ran two six-turn synthetic conversations with a server restart between runs. We divided the 3,840 generated tokens by the combined decode time. Mean KL covers 2,080 positions across 18 `adopt` prompts with refusal suppression disabled. It does not measure long-context accuracy.
