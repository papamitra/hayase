# Hayase changelog

[日本語](CHANGELOG_ja.md)

## Unreleased

- On GB10, NC groups prompt tokens by expert in batches of up to 2,048. It reuses unpacked weights without dropping routes or changing the accumulation order. The largest batch needs about 3 GiB of additional workspace. Smaller batches are selected when memory is tight.
- NC chat now respects temperature, top_p, top_k, min_p, repetition, frequency and presence penalties, and seed. With MTP, only committed target positions advance the random sequence and penalty history. The default remains greedy.
- The GB10 `nc-server` feature serves authenticated NC text chat on loopback with streaming, tool calls and up to 32,768 combined input and output tokens.
- On GB10, NC groups projections that share an input and reuses attention keys across eight heads during decoding. It stages value indices in shared memory and expands the draft shortlist while keeping full-vocabulary verification.
- NC on GB10 can verify two alternatives at the same position with `--mtp 2` when draft scores are close. Only accepted predictions update the draft history. The target still selects each token by full-vocabulary greedy decoding.
- NC on GB10 now stores a per-column exponent offset for BF16 feed-forward output matrices. This reduces the number of tiles requiring full-width storage and restores the original weight bits before use.
- GB10 NC computes attention for multiple positions in parallel and reads expert output weights in contiguous groups of 128 rows. Neither change modifies checkpoint precision.
- The GB10 NC session benchmark can match the six DeepSeek prompt length targets and output limits using `tools/nc_session_tasks.py --ds` with `NC_DS_BENCH=1`. This experimental greedy test measures internal generation time. The CLI context limit is unchanged.
- On GB10, NC skips reading expert output weights for pairs of zero activations while preserving the order of nonzero products.
- On GB10, NC can draft one or two tokens with `--mtp 1` or `--mtp 2`. Only drafts use a context-based shortlist. The main model verifies them against the full vocabulary. Use `--graph` to overlap expert reads with the main computation. MTP stays off by default.
- On GB10, NC now stores eligible BF16 tiles in 12 bits and packs groups of eight MXFP4 scales into 32 bits without rounding. It overlaps weight loads with decoding and uses TMA for the output head. The checkpoint is unchanged. `--inspect` estimates storage before compaction and `--stats` reports allocated model bytes.
- NC shares fixed weights across groups of 32, 16 or 4 prompt tokens while preserving recurrent update order.
- NC on GB10 uses interleaved expert weights, native FP4 unpacking and parallel vocabulary selection for faster greedy generation.

- The optional `model-nemochonk` feature adds `--nc-probe MODEL_DIR` to check the layer 14 router. Add `cuda` and pass `--experts` to check the routed branch on GB10. Experimental GPU-resident greedy text generation uses `--nc MODEL_DIR --prompt TEXT` with at most 2048 total tokens.
- With CUDA, NC generation and the expert probe accept an optional `--uncensor FILE` for a rank-three edit of the routed output. Use an unmodified checkpoint.
- Run `--nc-probe MODEL_DIR --tokenizer` to check ordinary Tekken token IDs and byte decoding.
- NC accepts a single `--chat TEXT` message and `--reasoning-effort low|high|max` (default high).
- Add `--graph` to replay separate CUDA graphs for NC input and generation.
- NC `--stats` reports token counts, time to first token after loading and tokenization, and total emitted tokens divided by elapsed time from first output to completion on stderr.

## 0.3.3 (2026-12-18)

- **R9700.** Default uses the bundled Strata-DS ranking, up to 101 GiB for the host expert cache and a 22,592 MiB VRAM weight budget. It keeps RAM experts through rank five and reads more SSD experts to improve accuracy. The SSD coverage threshold is 75% or 85% with a DSpark cold map. Restore the previous routing limits with `--host-tail-keep 4 --ssd-skip-coverage-pct 60`.
- **GB10.** Hayase supports Flash 1214 UD-IQ1_M with IQ4_NL Engram. Default now requires DSpark and enables io_uring and compact Q4 projections. It uses six expert routes for prefill and up to five for decode and verification. These approximations can change output. If buffer registration fails, use `--no-io-uring`.
- **Speculative decoding.** R9700 Default proposes up to three tokens, stopping when cumulative confidence falls below 0.35. Both GPUs can share Gumbel noise between DSpark and the target for unfiltered temperature-1 sampling. Fixed-seed results may change. Use `--no-dspark-gumbel` to disable sharing. Trigram drafting is optional.
- **Expert profiles and prompts.** [Offline tools](tools/expert-profile/README.md) collect and merge routing counts and export rankings and optional verification maps. Use `--bos-policy model|space|omit` to control the initial token. The default remains `model`.

### Upgrading from 0.3.2

Update the binary and presets together. Older binaries require an integer for `ssd_skip_coverage_pct`. Existing integer overrides still work. Replace removed preset paths in `--config` and `extends` with `r9700.toml` or `gb10.toml` for Default, or the corresponding `-quality.toml` file for full routing without a DSpark requirement. Check the effective settings with `--print-config`. See the [configuration guide](CONFIGURATION.md) for migration options.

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
