# Hayase changelog

[日本語](CHANGELOG_ja.md)

## Unreleased

- On R9700, DeepSeek V4.1 Flash 1214 UD-IQ2_XXS now launches selected attention, router and indexer kernels early to reduce gaps between GPU operations. Set `HAYASE_AQL_PAIRS=0` before startup to restore the previous launch order.
- DeepSeek, Mistral 5 Nano and Muse-Glimmer now share a FIFO queue with one active request and two waiting places. Accepted requests no longer expire after 30 or 60 seconds. A full queue returns HTTP 429 with `Retry-After: 2`. The `/health` endpoint reports the waiting count in `queued`.
- All three servers send SSE comments on prefill progress and after 10 seconds without a streaming event. Non-streaming response bodies are unchanged.
- Added optional per-request metrics for queue time, processing time, KV cache reuse and outcomes. Logging is off by default.
- DeepSeek V4.1 now treats a final `assistant` message as completed history by default. This allows a separate reply when sending an empty message in SillyTavern. Set `prefix: true` on the final message to continue a partial answer.
- Mistral 5 Nano now accepts inline PNG, JPEG, WebP and GIF images through Chat Completions and the Responses API using the encoder bundled with the official checkpoint. Image capacity depends on the total number of patches across all turns (48,400 on GB10 and 8,192 on R9700). GB10 reserves about 471 MiB more memory for images.
- DeepSeek V4.1 and Mistral 5 Nano reuse image embeddings even if images move or appear more than once. DeepSeek keeps up to 64 embeddings within a 256 MiB budget. Nano uses its existing GPU image buffer. Its prompt cache can resume from a checkpoint before the first image that changed.
- DeepSeek V4.1 now reuses the KV cache for matching text and image embeddings. The 16-image limit is replaced by a total of 32,768 image tokens per request, including history. DeepSeek and Mistral 5 Nano accept HTTP request bodies up to 256 MiB.

## 0.5.11 (2027-01-01)

- On GB10, Mistral 5 Nano now uses native GPU instructions to unpack MXFP4 weights. Existing model files work unchanged.
- Mistral 5 Nano on GB10 starts responding sooner when a prompt ends with a large partial batch. Grouping these tokens can change rounding and the generated text. During generation, the GPU also processes two columns of sparse expert weights per warp.
- On GB10, Mistral 5 Nano can use cuBLASLt for selected BF16 projections during long prompts. The new `nc-cublaslt` build feature is optional.

- On GB10, DeepSeek V4.1 shares more input data across Q5_K attention rows and reuses Q6_K shared expert weights during speculative verification. It also restores infrequently used IQ1_S experts in parallel.
- On GB10, set `gpu.k_tensor_prefill = true` to use Tensor Cores for attention, indexing, Engram and experts during DeepSeek V4.1 prefill. Engram gates also run on the GPU. The UD-IQ1_S preset enables this by default. FP16 rounding and changes in accumulation order can affect the output.
- On GB10, set `gpu.split_q6_attention = true` and `gpu.compact_q4 = false` to split Q6_K attention weights into 4-bit and 2-bit parts without changing their values. A separate copy normally costs about 2.4 GiB for Flash 1214 UD-IQ1_S.
- The GB10 preset `configs/gb10-ud-iq1-s.toml` shares the split weights between prefill and decode and shrinks the output layer's scratch buffer. It prunes some neurons in less frequently used experts to keep all experts in memory. This can change the output. After startup, Hayase reads no target or DSpark experts from the SSD and limits readahead on the target GGUF files. Engram and token embeddings still use the SSD.

## 0.5.10 (2026-12-29)

- DeepSeek V4.1 chat now supports stop strings and logit bias. The official recipe supports forced tool calls and JSON output validation. Responses clients can count input tokens before generation. See [API limits](SETTINGS.md#deepseek-api).
- DeepSeek V4.1 Chat Completions with the official recipe now continues a final `assistant` message by default. Set `prefix: false` on that message to start a new answer. The recipe does not support combining prefix continuation with function calling.
- DeepSeek V4.1 with the official recipe now accepts a final system or developer instruction in Chat Completions. This fixes HTTP 400 errors when SillyTavern requests a conversation summary.
- On R9700, DeepSeek V4.1 Flash 1214 shares the Gate and Up weight offsets across each wave when `wide_iq_gate` is enabled. UD-IQ1_S enables this by default. The UD-IQ2_XXS preset keeps its existing kernel.

## 0.5.9 (2026-12-29)

- GSQ-1.75 is now obsolete. Existing presets remain available, but we no longer test or benchmark this model for releases.
- On R9700, DeepSeek V4.1 Flash 1214 uses specialized kernels for Q5_K and Q6_K attention projections (Q_B and O_B) when verifying two to six positions together. These kernels preserve the order of accumulation and require no changes to model files.
- On R9700, DeepSeek V4.1 Flash 1214 now overlaps residual projection and normalization when verifying two to six positions together. This saves a GPU kernel launch without changing the order of floating-point operations within each reduction.
- On R9700, DeepSeek V4.1 Flash 1214 UD-IQ1_S and UD-IQ2_XXS now run KV compression and sparse attention selection on the GPU by default during decode windows of one to six positions. The published shard names enable this automatically. Set `HAYASE_INDEX_WINDOW=0` to disable it.
- DeepSeek V4.1 Flash 1214 on R9700 now speeds up generation by simplifying IQ2_XXS expert addressing and reusing decoded Q6_K shared expert weights across up to six positions. No configuration changes are needed.
- On R9700, DeepSeek V4.1 Flash 1214 now uses aligned 16-bit reads and shares address calculations between Gate and Up to speed up IQ1_S expert decoding. Existing GGUF files work without conversion.
- DeepSeek V4.1 Flash 1214 on R9700 accepts Unsloth’s Q8_0 DSpark draft via `--dspark`. Q2K-Q4K remains the default.
- Mistral 5 Nano reuses long documents when only the question changes. On R9700 it can also park up to eight conversations in RAM, subject to available memory. Set `HAYASE_NC_PARK_MIB=0` to disable parking. Extra prompt boundaries can change rounding and generated text.
- Mistral 5 Nano can retry malformed JSON arguments once before returning a single tool call. The retry shares the original token budget and never executes the tool.
- Mistral 5 Nano exposes authenticated `GET /metrics` in Prometheus text format, including queue depth, prompt reuse, draft acceptance and timings. It reports numbers only.
- Mistral 5 Nano now enables lookup by default on GB10 with MTP depth 2. It stays off by default on R9700. Set `HAYASE_NC_LOOKUP=0` to disable it, `1` or `2` for two candidates, or `12` for the GB10 default. The latter uses about 302 MiB of extra GPU memory and can speed up repetitive edits by proposing up to 12 tokens during greedy generation. Sampling uses at most two.
- On GB10, Mistral 5 Nano processes attention projections in 256-token tiles to reduce prefill time for long prompts.
- On GB10, Mistral 5 Nano now uses Q8 for shared experts and dense FFNs by default. This saves about 1.28 GiB of model memory and can change generated tokens. Set `HAYASE_NC_EXTRA_Q8=0` to disable this conversion. Disabling low-bit decoding also disables it unless explicitly requested.
- On GB10, Mistral 5 Nano now groups up to 16,384 prompt tokens by expert. For chunks of at least 8,192 tokens, the W2 projection uses BF16 Tensor Cores when both expert matrices have compact scales. Rounding can change generated tokens. Set `HAYASE_NC_W2_WMMA=0` to keep the sparse FP32 path.
- Mistral 5 Nano on R9700 can now reuse the shared part of a conversation when a client omits earlier reasoning. Recurrent checkpoints use host RAM and share the existing GPU attention cache.
- On R9700, Mistral 5 Nano now uses BF16 matrix instructions with FP32 accumulation for attention projections in full 256-token prefill tiles. This speeds up long prompts and may change generated text.
- The Responses API distinguishes invalid tool arguments, unknown or ambiguous tool names and backend failures. Diagnostics omit tool names, arguments and message contents.
- The Responses API now accepts a tool name without its namespace when it identifies exactly one registered tool. Exact matches take precedence.
- The Responses API now accepts client-side tools alongside optional web search, image generation and tool search declarations. Hayase only passes supported client tools to the model.
- On R9700, Mistral 5 Nano now supports systemd readiness notifications and non-loopback listening with an explicit `HAYASE_ALLOWED_IPS` list.
- Added stateless `POST /v1/responses` for Codex CLI across all models, with JSON, streaming, and client-side tool calls.

## 0.5.8 (2026-12-26)

- Simplified server startup. Mistral 5 Nano enables graphs and MTP depth 2 by default. Muse loads DFlash-2 from the model’s `assistant` directory. On R9700 the server recognizes published DeepSeek 1214 shard names and discovers the matching preset, tokenizer and draft. See [model settings](SETTINGS.md).
- Mistral 5 Nano now runs on Radeon AI PRO R9700. Build with `nc-hip-server` and keep the matching `libnc_hip.so` next to the executable. Hayase places frequently used experts in VRAM and adjusts placement during generation.
- On R9700, the loader converts linear attention Q/K/V/Z to Q4 with LDLQ and the output head, shared experts and dense FFNs to Q8. These defaults can change the output. To disable these conversions, set `HAYASE_NC_FIXED_Q4=0`, `HAYASE_NC_HEAD_Q8=0` and `HAYASE_NC_EXTRA_Q8=0`. [Additional Q8 options](tools/expert-profile/README.md#additional-fixed-q8-matrices-on-r9700) include `HAYASE_NC_EXTRA_Q8=all`.
- R9700 prefill groups up to 16,384 tokens by expert and shares W2 weights across up to 32 routes. The WMMA path rounds activations to BF16, which can change generated tokens. Set `HAYASE_NC_W2_WMMA=0` to use the sparse kernel.
- On GB10, set `HAYASE_NC_LOOKUP=1` with Mistral 5 Nano and MTP depth 2 to reuse matching token sequences as drafts. This can speed up code edits with repeated text. Off by default.
- Mistral 5 Nano on GB10 decodes MXFP4 expert weights more efficiently during prefill.
- Mistral 5 Nano on GB10 now reuses expert weights across up to 32 routes during prefill, slightly reducing processing time for long prompts.

## 0.5.7 (2026-12-25)

- On R9700, `--config auto` selects a dedicated preset for DeepSeek V4.1 Flash 1214 UD-IQ1_S when the first shard retains its original filename. The preset keeps all experts in VRAM and RAM and increases the DSpark verification width to 5. Sparse prefill can change the output. If memory is insufficient, use `--config configs/r9700.toml`.

## 0.5.6 (2026-12-25)

- Mistral 5 Nano on GB10 now defaults to BF16 prompt processing and lower-bit copies of selected weights for generation. These changes speed up long prompts and generation and can change the output. The extra copies use about 2.1 GiB of memory. Set `HAYASE_NC_TENSOR_PREFILL=0` and `HAYASE_NC_LOW_BIT_DECODE=0` to restore the previous settings.
- Muse-Glimmer on GB10 supports Unsloth Q8_0 and optimizes DFlash-2 generation for it. Hayase prefers Q8_0 when present in the official model directory. Set `HAYASE_MUSE_Q8_0=off` to use NVFP4.
- Mistral 5 Nano now queues up to two requests for up to 60 seconds, like Muse-Glimmer. HTTP 429 responses include a reason and a retry delay.
- Muse-Glimmer accepts SillyTavern's defaults of `frequency_penalty: 0`, `presence_penalty: 0` and `n: 1`. Nonzero penalties and multiple responses remain unsupported.

## 0.5.5 (2026-12-24)

- On R9700, `--config auto` selects the standard GSQ preset for the original GSQ-1.75 first-shard filename. It uses a DSpark threshold of 0.30 and can skip prompt routes, which may change output. Use `--config configs/r9700.toml` to restore the previous behavior.

- An optional R9700 GSQ preset keeps all main-model experts in VRAM or RAM when capacity permits.

- **R9700 decode.** GSQ-RCO now batches BF16 router projections during verification and tunes Q5_K attention projections for short windows. No configuration change is needed.
- **GSQ-RCO on R9700.** Long prompts now batch BF16 routing and use smaller Q5_K tiles. Hayase computes the Q5_K offset correction sum once per input block. The optional `configs/r9700-gsq.toml` also enables approximate prefill and can change generated text.

- **R9700 prefill.** Hayase now uses RDNA 4 matrix instructions for Q5_K projections and batches Q5_K Engram projections during long prompts with GSQ-RCO IQ1_M. Large Q5_K shared expert batches use Q8 activations when expert WMMA is enabled. This can change generated text.

- **DeepSeek V4.1 Flash 1214.** The R9700 can now load GSQ-RCO IQ1_M with its separate Engram table via `--ple` or `paths.ple`. The bundled MXFP4 DSpark draft is also supported. Existing checkpoints and configurations work unchanged.

- **R9700 expert caching.** Both R9700 presets now use ClassLRU during DeepSeek generation to keep frequently reused experts in VRAM. This changes which RAM-backed experts are evicted and can change generated text when routes are skipped.

- **R9700 DSpark verification.** The optional `--dspark-skip-lone-ssd` flag can save an SSD read when only one weak route in a layer needs it. This can change generated text. The default behavior is unchanged.

- **R9700 DSpark attention.** For verification windows of two to five positions, the GPU can normalize queries while updating the FP16 KV cache. The first output projection now writes Q8 blocks directly for the second projection, avoiding a separate packing step.

- **R9700 expert inference.** IQ1_S gate and up projections in short batches now reuse each activation across two weight rows. This speeds up these projections while preserving the order of operations in each dot product.

- **R9700 DSpark profiling.** `tools/r9700_draft_cache.py` measures draft expert use and VRAM misses per layer in a disposable build. Replay a second trace to estimate how a proposed allocation would affect misses on different inputs.

- **R9700 DSpark proposals.** The default DeepSeek preset now proposes up to four tokens per step with the same cumulative confidence threshold of 0.35. Use `--dspark-width 3` to restore the previous limit. The experimental sparse preset keeps its three-token limit.

- **R9700 profiling.** `tools/r9700_decode_gaps.py` combines a session timeline with GPU traces to report how much transfer time overlaps inference and how much idle time overlaps SSD waits during generation. Use `tools/r9700_instrument.py --handoffs` and pass its build's log to `--stages` to separate router readback and waits before and after SSD notification.

- **R9700 expert placement and DSpark verification.** DeepSeek now uses the same statistics from six public datasets measured on Flash 1214 UD-IQ2_XXS to rank experts for VRAM and RAM and to filter low-frequency routes during verification. This can change generated text. With the R9700 presets, use `--dspark-cold-map none` to disable the map or `--expert-profile builtin:strata-ds` to restore the previous ranking and disable automatic map selection.

- **R9700 GPU stalls.** Set `HAYASE_PIN_HOST_EXPERTS=1` to reduce [GPU queue evictions](https://github.com/papamitra/hayase/issues/1) when Linux moves expert cache pages. This optional setting requires enough lockable RAM for the caches and may increase startup time. It reserves at least 16 GiB of available RAM when sizing the caches to reduce memory pressure at startup.

- **DeepSeek on R9700.** The optional `configs/r9700-sparse.toml` preset skips some expert work in long prompts and speculative verification, uses matrix instructions for full attention windows and allows a larger RAM cache. It can change generated text. Sparse routing remains off by default.

- **R9700 decode.** DeepSeek can run the resident shared expert alongside routed experts during verification of two to four positions. Detailed kernel profiling and shared-expert output edits use the serial path.

- **R9700 prefill.** DeepSeek processes up to 16 query positions together during attention to reduce kernel launches on long prompts.

## 0.5.4 (2026-12-20)

- **DeepSeek on R9700.** Hayase overlaps expert transfers with computation and reuses weights during speculative decoding. It also registers large host caches in smaller groups to reduce GPU queue evictions during startup.
- **VRAM use.** Batches of up to 512 tokens now use idle prefill VRAM for expert weights by default. Larger batches reclaim that space. This can change generated text. Set `HAYASE_PREFILL_LOAN=0` to disable it.
- **Diagnostics.** Use `tools/trace-kfd.bt` and the `--timeline` option of `tools/session_bench.py` to investigate pauses. `tools/r9700_profile.py` reports gaps in GPU activity and their overlap with expert read waits.

## 0.5.3 (2026-12-20)

- Muse-Glimmer queues up to two requests for up to 60 seconds while another request runs. HTTP 429 responses now include a reason and a retry delay.

## 0.5.2 (2026-12-20)

- Muse-Glimmer accepts `store: false` in OpenAI-compatible requests. Requests to store completions (`store: true`) return HTTP 400.

## 0.5.1 (2026-12-20)

- **Faster long prompts on GB10.** After 8,192 tokens, Muse-Glimmer shares attention data across four input positions during wide prefill and overlaps memory reads with computation. It still attends to the full history in global layers and uses up to 256 MiB of extra workspace.

- **256K context for Muse-Glimmer on GB10.** Chat and completions now support up to 262,144 tokens across input and output. DFlash-2 retains a bounded history, so its memory use stays nearly constant on long prompts. The image budget remains 8,192 tokens per request. Set `HAYASE_MUSE_MAX_OUTPUT` to cap server responses separately.

## 0.5.0 (2026-12-20)

- **Optional refusal suppression for Muse-Glimmer.** Pass `--uncensor FILE.npz` to the CLI or server to apply mrfakename’s edit without modifying the original weights.
- **Image input for Muse-Glimmer on GB10.** Send inline PNG and JPEG images in chat, including requests that use tools. The server reserves memory for the vision weights and workspace at startup.
- **Muse-Glimmer function calling.** Chat accepts tool definitions and results and returns function calls in regular or streaming responses. The client executes the functions.
- **Text chat for Muse-Glimmer on GB10.** The server uses the official `chat_template.jinja` and returns reasoning separately from the answer. Chat and text completions support streaming, `temperature`, `top_p`, `top_k` and `seed`. Generation stops when a disconnect is detected.
- **Faster prefill and decoding.** Muse builds require cuBLAS. The default `wide` mode falls back to `tensor` if the additional 47 GiB is unavailable. Both use FP16 for some operations, which may change generated tokens. Set `HAYASE_MUSE_PREFILL=fp32` for the original computation. The server reuses matching prefixes from the last request.
- **Optional DFlash-2 for greedy decoding.** Set `HAYASE_MUSE_ASSISTANT` on the server or pass `--assistant DIR` to the CLI. The CLI accepts `--draft-width 2|4|8|12|16` to override automatic sizing.

## 0.4.1 (2026-12-19)

- **NemoChonk prompt batches on GB10.** Hayase now groups up to 4,096 tokens by expert when memory allows. Reusing index storage for attention scores limits the extra workspace to about 0.9 GiB compared with the previous 2,048-token maximum.
- **Long prompts on GB10.** NemoChonk now shares index reads across four prompt tokens and reuses restored BF16 weights across prompt batches. It reads four tokens together during matrix projections, including routing and recurrent output, processes selected keys in pairs, and reuses decoded expert scales across columns. After 65,536 tokens, it scans the index in segments to improve cache reuse.
- **Experimental Muse-Glimmer support on GB10.** Build with `--features model-muse,cuda` and use `--muse DIR --prompt TEXT` for greedy text completion with Muse-Glimmer-1.5-30B-NVFP4. Input and output share an 8,192-token limit. The CLI uses FP32 activations, native FP4 conversion and up to eight prompt tokens per weight read. Pass `--timing` to report first-token and decode times on stderr. Build with `--features muse-server` and run `hayase-server --muse DIR` with `HAYASE_API_KEY` set for local, non-streaming `/v1/completions` on port 8092. Images, chat API requests and assistant weights are unsupported.
- **GB10 performance.** NemoChonk processes longer prompt batches and shares weights across tokens routed to the same expert. It shares recurrent calculations across pairs of channels, combines results from two expert routes at a time, and reuses attention values during prompt processing. MTP verification shares index reads across candidates, including branches. Lossless packing reduces the bytes read for typical index keys while reserving space for full FP32 values.
- **NemoChonk chat on GB10.** After an edit, Hayase can resume from checkpoints spaced 8,192 tokens apart within a cached prompt.
- **NemoChonk on GB10.** The chat API now accepts up to 262,144 tokens including output. It can reuse shared instructions and tools across chats and resume either of two recent prompts. Cache capacity depends on available memory.
- **GB10.** DeepSeek support is obsolete and no longer included by default. Use `--features nc-server` for NemoChonk. The legacy DeepSeek CLI remains available with `--features cuda,model-deepseek41`. A plain Cargo build now includes only the common CLI. On R9700, `hip` still selects DeepSeek.

## 0.4.0 (2026-12-19)

- **NemoChonk Nano 95B A7B Preview (NC) on GB10.** Hayase keeps the official BF16/MXFP4 weights on the GPU, compresses them losslessly and groups up to 2,048 input tokens by expert. The largest batch adds about 3 GiB of workspace. Hayase selects smaller batches when memory is tight.
- **NC chat API.** Build with `nc-server` and run `hayase-server --nc MODEL_DIR`. The existing `hayase --nc MODEL_DIR --serve` command still works. The API supports authenticated text chat, streaming and tool calls with up to 32,768 input and output tokens combined. Greedy decoding is the default. Requests can set temperature, candidate filters, penalties and seed. The single-request CLI supports 2,048 total tokens.
- **NC speculative decoding.** With `--graph --mtp 2`, Hayase drafts up to two tokens and verifies them against the full vocabulary. MTP is off by default. Optional refusal suppression requires a separate edit file.

## 0.3.3 (2026-12-18)

- **R9700.** Default uses the bundled Strata-DS ranking, up to 101 GiB for the host expert cache and a 22,592 MiB VRAM weight budget. It keeps RAM experts through rank five and reads more SSD experts to improve accuracy. The SSD coverage threshold is 75% or 85% with a DSpark cold map. Restore the previous routing limits with `--host-tail-keep 4 --ssd-skip-coverage-pct 60`.
- **GB10.** Hayase supports Flash 1214 UD-IQ1_M with IQ4_NL Engram. Default now requires DSpark and enables io_uring and compact Q4 projections. It uses six expert routes for prefill and up to five for decode and verification. These approximations can change output. If buffer registration fails, use `--no-io-uring`.
- **Speculative decoding.** R9700 Default proposes up to three tokens, stopping when cumulative confidence falls below 0.35. Both GPUs can share Gumbel noise between DSpark and the target for unfiltered temperature-1 sampling. Fixed-seed results may change. Use `--no-dspark-gumbel` to disable sharing. Trigram drafting is optional.
- **Expert profiles and prompts.** [Offline tools](tools/expert-profile/README.md) collect and merge routing counts and export rankings and optional verification maps. Use `--bos-policy model|space|omit` to control the initial token. The default remains `model`.

### Upgrading from 0.3.2

Update the binary and presets together. Older binaries require an integer for `ssd_skip_coverage_pct`. Existing integer overrides still work. Replace removed preset paths in `--config` and `extends` with `r9700.toml` or `gb10.toml` for Default, or the corresponding `-quality.toml` file for full routing without a DSpark requirement. Check the effective settings with `--print-config`.

## 0.3.2 (2026-12-15)

- **DeepSeek V4.1 Flash 1214.** The README now covers 1214 setup and omits the previous preset benchmarks. A dedicated 1214 refusal suppression vector is available with `--uncensor assets/abl/v41-1214-mrfakename.abl`. The 1017 vector keeps its original path. Timing and trace events identify both revisions from GGUF metadata.
- **R9700 defaults.** `auto` and `r9700.toml` select long. It uses 16K prefill chunks, a 22,080 MiB weight cache and recent routing history. It skips upper layers in intermediate chunks when a later chunk can rebuild their state. During decode and verification, disk-only experts through rank two are eligible when local routes cover less than 60% of the weight. Outputs and edit latency can change. To restore 0.3.1 settings, use `--config configs/r9700-balanced.toml --prefill-chunk 8192 --vram-cache-mib 24640 --no-route-history`.
- **Long prompts.** Hayase reduces attention indexing and Engram work. R9700 also batches SSD reads, improves expert cache startup and accelerates large expert projections. Optional `--rebuild-upper-cache` resets upper-layer routing history when rebuilding KV state and may increase SSD reads.
- **Chat API.** Build with `deepseek-recipe` and set `HAYASE_CHAT_BACKEND=recipe` to render prompts without a Jinja file. Existing Jinja configurations still work. Set `HAYASE_MODEL_ALIAS` to accept one previous model ID while reporting the active ID.
- **Sampling.** The API now defaults to `custom` and honors temperature and top_p during thinking. Both default to 1.0. Use `HAYASE_SAMPLING_MODE=greedy` for the previous behavior or `sampling_mode: recipe` on the Recipe backend for its sampling rules. The CLI remains greedy. GPU builds require hipCUB or CUB headers.
- **Experimental options.** Expert read prediction, adaptive DSpark width, short HIP tiles, clustered indexing, partial IQ loading and wide IQ gate projections are opt-in. Some can change outputs. See the README for details.

## 0.3.1 (2026-12-14)

- **R9700 default.** `auto` and `r9700.toml` now select balanced. Long prefill uses WMMA with all six routes. Decode keeps host-cached experts through rank four. Across three 4K prompts, prefill rose from 325 to 453 tok/s and decode fell from 42.33 to 35.87 tok/s. Mean KL over 512 public teacher positions fell from 0.3315 to 0.2720. Select `r9700-classic.toml` for the previous default. Fast and low-io retain their settings.
- **Long prompts and chat edits.** Hayase scores fewer index candidates, reads further ahead from SSD on R9700 and retains the preceding prefill batch for reuse after edits. The new `--prefill-chunk 16384` option may require a smaller VRAM weight cache and can change generated text.
- **Memory settings.** Compressed KV storage now follows each layer’s compression ratio. Remove `cache.placement_base_mib` and `--placement-base-mib` from custom settings.
- **Chat API.** Omitted or automatic reasoning effort now enables thinking, which can increase latency and output token usage. Set `reasoning_effort` to `"none"` for direct answers.

## 0.3.0 (2026-12-14)

- **Chat server.** Build with `server` for an OpenAI-compatible API with streaming, tool calls and cross-session system prompt reuse. Disconnects cancel generation. Image input requires an external encoder.
- **R9700 presets.** The default and fast presets have traded places. The default now uses six experts during long prefill. Choose `r9700-fast.toml` to keep the previous four-expert prefill with WMMA.
- **Long contexts.** DeepSeek V4.1 skips noncandidate index blocks. At 256K with FP16 KV, compressed KV uses 384 MiB less GPU memory. Both GPU presets put that space toward expert caching, which can change outputs when pruning is enabled.
- **GB10.** Batched expert and attention operations reduce GPU launches and transfers. The optional `gb10-prefill.toml` preset cuts SSD reads by pruning routes and can change output.
- **Benchmarks.** The README now reports PP4K, PP16K and decode speed separately. The previous KL results remain available for reference.

## 0.2.3 (2026-12-14)

- **Long prompts** benefit from faster expert grouping and index selection on both platforms. On R9700, attention projections reuse weights across up to 128 tokens and MoE layers share weights across up to 64 tokens per expert. Distributing expert sums across GPU lanes increased combined prefill throughput for 7,000- and 7,001-token synthetic prompts from 658.0 to 675.5 tok/s with identical output.
- **R9700** reuses expert weights across prompt tokens and keeps text embeddings on the GPU during decoding and draft verification, avoiding 100 KiB of transfers per token. With dual SSDs, a test of weight sharing reduced total prefill time from 40.74 to 40.53 seconds across 15 synthetic prompts. All outputs matched. The baseline included a 51 ms GPU queue eviction.
- **Dual SSDs** now recover more quickly when an outdated speed estimate sends most expert reads to one drive. On R9700 with the dynamic expert cache and drive speed estimates reset for each of 15 synthetic prompts, total prefill time fell from 41.30 to 40.80 seconds. Output was identical.
- **Speculative decoding** on R9700 batches query and KV projections, uses a lookup table for IQ2_S signs and reuses Q8_0 weights across draft tokens. Sharing weights reduces repeated reads during verification without changing the order of the arithmetic.
- **DSpark** reuses CPU buffers and normalizes multiple rows together. On R9700, the faster Markov projection cut total draft time from 2.712 to 2.624 seconds across 15 synthetic prompts. Proposed tokens, confidence scores and generated output matched.
- **R9700 benchmarks** now report prefill, decode and mean KL for the default, fast and direct presets on four public inputs. [Compare the presets](https://github.com/papamitra/hayase/blob/0.2.3/README.md#preset-benchmarks).

## 0.2.2 (2026-12-14)

- **Long prompts and generation.** Hayase reduces GPU synchronization on R9700 and GB10. On R9700, it also batches DSpark verification and prefetches Engram data. In a synthetic test with 3,000-token prompts, prefetching reduced average prefill time from 9.85 to 9.44 seconds.
- **Faster startup.** R9700 can load experts from 2 SSDs in parallel with direct I/O and `--expert-mirror`. Startup time fell from 65.79 to 58.78 seconds in a dual-SSD test.
- **Preset comparisons.** The optional `teacher-bench` feature lets you compare prefill and decode speeds alongside KL divergence from a reference model. See the [benchmark results](https://github.com/papamitra/hayase/blob/0.2.2/README.md#preset-benchmarks).
- **HIP default.** Hayase now defaults to `HSA_ENABLE_MWAITX=0` to reduce CPU wait latency. This may increase power use. Set `HSA_ENABLE_MWAITX=1` to restore power-saving behavior.
