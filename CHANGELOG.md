# Hayase changelog

[日本語](CHANGELOG_ja.md)

## Unreleased

- **R9700 default.** `auto` and `r9700.toml` now select long. Eligible intermediate text chunks skip upper layers that a later chunk can rebuild. Decode and verification fetch disk-only experts through rank two when local routes cover less than 60% of the weight. Outputs and edit latency can change. Use `--config configs/r9700-balanced.toml` for the previous preset.

- **Server compatibility.** Set `HAYASE_MODEL_ALIAS` to accept a previous model ID during a model switch. Responses still identify the active model. No alias is accepted by default.

- **DeepSeek V4.1 diagnostics.** Timing and trace output now identify Flash 1017 and 1214 by GGUF version. Other or missing versions use the generic Flash label. The start event follows a successful GGUF open.

- **Long prompt comparisons.** With `--prompt-skip`, the optional `--rebuild-upper-cache` resets upper-layer expert history when a later chunk replaces the upper KV state. This reduces differences caused by skipping intermediate chunks, but can increase SSD reads and change approximate decode.

- **R9700 expert prefill.** With `--wmma-experts`, IQ2_XXS, IQ1_S, IQ2_XS and IQ2_S gate/up batches and IQ2_XS and IQ2_S down batches of more than 128 positions pack weights and activations in groups of 16 rows and share scales across adjacent eight-element dot products. Down projections also use uniform loop bounds across waves. The FP32 addition order is unchanged. R9700 now unpacks each 256-element IQ weight block in one workgroup to reduce preparation time.
- **R9700 startup.** Hayase now loads copied expert caches of at least 1 GiB into RAM before registering them with the GPU to shorten model startup. If allocation or registration fails, it retries with the previous allocator.
- **Long text prefill.** Optional `--skip-interior` with `--prompt-skip` avoids upper-layer work on intermediate chunks whose local state will be replaced. Edits can reuse a partial checkpoint when enough text follows to rebuild the upper layers. This can reduce SSD reads, increase replay for shorter edits and change cache-dependent decode results.
- **Engram.** DeepSeek V4.1 speeds up CPU gating by processing two residual streams together while keeping the FP32 addition order within each stream.
- **Long prompts.** DeepSeek V4.1 now narrows the ranking work for long attention indexes while checking every score. On R9700, full 640-key attention batches now store weights and defer value sums to reduce intermediate writes. R9700 processes six positions per expanded IQ gate/up tile instead of four and reuses each FP32 index key across heads. With dense WMMA and sufficient scratch space, R9700 processes up to 128 Engram projections together. For chunks of at least 2,048 positions, it can reuse frequent Q8-input Engram projections within each layer using up to 50 MiB of additional host cache. With 16K prefill and dense WMMA enabled, projection batches grow from 128 to 512 positions when memory permits (about 118 MiB extra VRAM). For batches of 512 positions, R9700 shares KV and wide Q8 projection weights across more positions without changing the accumulation order. No configuration change is needed.
- **R9700 inference.** With direct I/O and io_uring, prefill can read two queued experts together from 128 tokens onward. Q2_K expert down projections share weights across eight positions and reuse each activation sum across four outputs. Short verification batches can process up to 24 Q8 routes per launch. With `--wmma-experts`, large IQ2_XXS and IQ1_S gate/up batches can use matrix cores while retaining the original eight-element dot products. Each half-wave loads a different group of weights and activations to reduce duplicate reads. For IQ2_XS and IQ2_S down projections above 128 positions, the GPU shares inputs across 32 output rows when scratch space permits. The optional `--wide-iq-gate` accelerates large IQ gate/up batches and can change outputs.
- **Chat server.** The optional `deepseek-recipe` feature adds official DeepSeek V4.1 prompt rendering. Set `HAYASE_CHAT_BACKEND=recipe` to run without a Jinja file and treat literal special-token spellings in messages as ordinary text. Existing Jinja configurations continue to work.
- **Chat sampling.** The API now defaults to `custom` and honors temperature and top_p even during thinking. Both default to 1.0. GPU sampling supports seed, top_k, min_p and repetition, frequency and presence penalties. Use `sampling_mode: recipe` on the Recipe backend for official temperature and top_p rules. Set `HAYASE_SAMPLING_MODE=greedy` to restore the previous behavior. The CLI stays greedy. GPU builds require hipCUB or CUB headers.
- **R9700 balanced.** Recent routing history now guides expert cache eviction. Balanced uses 16,384-token chunks and a 22,080 MiB weight cache. With route history, ABL1 and DSpark enabled, prefill was 11.6% faster than the previous 8K configuration over two runs of three 16K prompts. SSD reads increased during generation and outputs can change. To restore the 0.3.1 defaults, use `--config configs/r9700-balanced.toml --prefill-chunk 8192 --vram-cache-mib 24640 --no-route-history`.
- **Experimental inference options.** Try expert read prediction, adaptive DSpark width, short IQ tiles on HIP, clustered long-context indexing or partial IQ loading. All five are off by default. Cache placement and batch boundaries can affect approximate presets. Clustered indexing and partial IQ loading change the computation. See the README for requirements and timing counters.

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
- **R9700 benchmarks** now report prefill, decode and mean KL for the default, fast and direct presets on four public inputs. [Compare the presets](README.md#preset-benchmarks).

## 0.2.2 (2026-12-14)

- **Long prompts and generation.** Hayase reduces GPU synchronization on R9700 and GB10. On R9700, it also batches DSpark verification and prefetches Engram data. In a synthetic test with 3,000-token prompts, prefetching reduced average prefill time from 9.85 to 9.44 seconds.
- **Faster startup.** R9700 can load experts from 2 SSDs in parallel with direct I/O and `--expert-mirror`. Startup time fell from 65.79 to 58.78 seconds in a dual-SSD test.
- **Preset comparisons.** The optional `teacher-bench` feature lets you compare prefill and decode speeds alongside KL divergence from a reference model. See the [benchmark results](README.md#preset-benchmarks).
- **HIP default.** Hayase now defaults to `HSA_ENABLE_MWAITX=0` to reduce CPU wait latency. This may increase power use. Set `HSA_ENABLE_MWAITX=1` to restore power-saving behavior.
