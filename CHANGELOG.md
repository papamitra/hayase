# Hayase changelog

[日本語](CHANGELOG_ja.md)

## Unreleased

- **Documentation.** The README now covers server setup and a short R9700 benchmark. Detailed options are in the [configuration guide](CONFIGURATION.md).

- **R9700 accuracy.** Default keeps RAM experts through rank five and reads more SSD experts during decode and verification. This can improve accuracy at the cost of speed and additional disk reads. Update the binary with the preset. Older binaries require an integer for `ssd_skip_coverage_pct`. Use `--host-tail-keep 4 --ssd-skip-coverage-pct 60` to restore the previous routing limits.

- **R9700 DSpark.** Default now limits draft length using cumulative confidence (0.35). This can change verification batches and output. Restore the previous rule with `--no-dspark-cumulative --dspark-confidence 0.55`.

- **R9700 decode.** Short batches now sum expert outputs and update the residual streams in one GPU kernel. This saves an intermediate write and a kernel launch while preserving the order of additions.

- **R9700 sampling.** Default shares Gumbel noise between the server and DSpark for unfiltered temperature-1 sampling without penalties. This can improve draft acceptance and changes fixed-seed output. Use `--no-dspark-gumbel` for the previous sampler.

- **R9700 memory.** Default raises the host expert cache limit to 101 GiB and adds 512 MiB to the VRAM weight budget, now 22,592 MiB with 512 MiB of headroom. HIP reserves 14 GiB of host memory when sizing the cache, down from 16 GiB. Expert placement and output may change.

- **DeepSeek V4.1 expert profiles.** Collect prefill routing by domain and role with `--expert-stats-out`. The offline tools can merge separately collected corpora, including Strata-DS inputs, and export counts or STRP v1 rankings for `--expert-profile`.

- **R9700 DSpark.** Default now proposes up to 3 tokens per round (previously 4). An optional local `--dspark-cold-map` can further reduce SSD reads during verification and may change output. The map accepts different numbers of IDs per layer, so you can apply one selection-rate threshold across layers. Existing 64-ID rows still work.

- **R9700 startup placement.** Default uses the bundled Strata-DS ranking across all layers to fill VRAM and RAM. All VRAM expert slots are replaceable. SSD reads and output may change. Pass a local JSON file with `--expert-profile` to keep the previous placement policy.

- **DeepSeek V4.1 expert placement.** Convert local hit counts with `--ds41-import-counts` and use the resulting profile for cache placement. The optional `--dspark-skip-from` and `--dspark-cold-count` pair limits DSpark verification skips to low-ranked, infrequently used experts available only on disk. Output and SSD reads may change.

- **DeepSeek V4.1 speculative decoding.** Use `--trigram-draft` to find the latest match for the last three tokens in the request history and propose up to five following tokens by default. Hayase updates match rates even when DSpark takes over. This option is off by default and cannot be combined with `--adaptive-ngram`.

- **GB10 defaults.** `gb10.toml` and CUDA `--config auto` now use the Tuned settings. Prefill keeps six routes. Decode and verification use at most five. Q4 projections and skipped SSD reads may reduce accuracy. If io_uring registration fails, pass `--no-io-uring`. Quality is unchanged. The [configuration guide](CONFIGURATION.md) lists the flags to restore the previous default.

- **GB10 decoding.** Hayase now rearranges the resident Q6_K output weights at startup for more efficient reads and preloads groups of products during refusal suppression. Both changes preserve the stored values and accumulation order.

- Small IQ1_S expert batches on GB10 now reuse inputs across two rows or decode each weight block once for up to four token positions that use the same expert. The weight format and accumulation order are unchanged.

- **GB10 expert routing.** Short Q8 batches send routing information with the activation kernel. When routes are skipped, small batches can ignore unused slots during reduction, saving a buffer clear and preserving the addition order.

- **Optional approximate decoding.** CUDA can use 4-bit copies of attention and draft output matrices for short batches with `--compact-q4`. Aligned weight reads and fewer unpacking instructions speed up these projections without changing the quantization. With ranked SSD filtering, `--decode-experts` can further limit expert computation. GB10 Default enables both.

- **GB10 Engram.** Short verification windows can share one Engram projection across up to six positions. Existing projection cache entries still take precedence.

- **GB10 sampling.** The CUDA server can share Gumbel noise between DSpark and the target to improve proposal acceptance. GB10 Default enables `--dspark-gumbel` for unfiltered temperature-1 sampling without penalties. This changes fixed-seed output. Use `--no-dspark-gumbel` to disable it.

- **GB10 Engram reads.** With parallel weight reads enabled, Hayase can fetch Engram rows through io_uring while earlier layers run. If the ring cannot be created, Hayase keeps using its worker threads.

- **GB10 projections.** Short Q6_K projections now overlap weight loads when processing five or six positions together. The weight format and accumulation order are unchanged.

- **GB10 sampling.** With full routing and unfiltered temperature-1 sampling, DSpark previews the next target draws to stop proposing unlikely matches earlier. The target still selects every token. Greedy decoding keeps the previous stopping rule.

- **Inference presets.** Both GPUs now offer Default and Quality. Replace references to `r9700-fast.toml` and `gb10-fast.toml` in `--config` and `extends` with `r9700.toml` and `gb10.toml`, respectively. Individual tuning options remain available. Use R9700 default for the former R9700 long preset and R9700 quality for direct with disk pruning disabled. The GB10 default and CUDA auto now require DSpark. For full routing without DSpark use GB10 Quality. Shared GPU optimizations and token limits now default in Rust, so check omitted settings in custom TOML files with `--print-config`.

- **DeepSeek V4.1 prompts.** The server and CLI now accept `engine.bos_policy` or `--bos-policy` to replace the initial BOS with a space (`space`) or skip it (`omit`). The default `model` preserves existing behavior.

- **R9700 inference.** Hayase now selects six of 384 experts within one GPU wave, reads groups of four logits for greedy selection and reduces data movement in residual calculations. These optimizations adapt [Plasm](https://github.com/ROCm/plasm) techniques to the HIP backend. DSpark passes its short Markov input directly to the GPU kernel, avoiding a blocking copy during drafting. Presets and quantization are unchanged.

- **GB10 expert kernels.** CUDA uses byte permutations to decode IQ2_XS weights and short IQ2_XXS projections. Batched IQ1_S and IQ2_XXS down projections reuse each activation across two output rows. Short groups of tokens routed to the same expert use smaller tiles or parallel reductions for IQ1_S, IQ2_XXS and IQ2_XS. No preset changes are needed.

- **GB10 expert processing.** More IQ formats now share input tiles during prompt processing. With `--io-uring`, parallel readers can prefetch prompt weights into spare buffers while fixed buffers remain available for decoding and draft verification. No additional cache allocation is required.

- **GB10 text prefill.** CUDA now batches routing results for wide prompts with all six experts enabled. The optional `configs/gb10-long.toml` preset uses 4,096-token batches and skips upper-layer computations that cannot affect the retained state. It needs more workspace than `gb10-quality.toml`.

- **GB10 IQ1_S experts.** CUDA now decodes eight weights with two byte permutations during prompt processing and generation. The lookup table takes half the space and preserves the original signed values and accumulation order.

- **DeepSeek V4.1 Flash 1214.** Hayase can now read the IQ4_NL Engram table in UD-IQ1_M GGUF shards. Both GPU backends unpack the selected rows directly from the original weights.

- **Experimental R9700 prefill options.** Set `HAYASE_FUSE_DOWN=1` to quantize directly into the IQ2_XS/S down projection layout or `HAYASE_SHARE_KV=1` to share KV reads when scoring adjacent full attention windows. With interior skipping and the ordered Q8 path, `HAYASE_LAYER_PAIR=1` can reuse expert weights across two complete interior chunks of 4K or more. It reserves twice the prompt workspace capacity at startup and may require a smaller VRAM cache. Cache-dependent expert skipping can change subsequent logits. All three options default to off.

- **R9700 expert prefill.** The Q8 WMMA path for IQ1_S and IQ2_XXS now reuses one scale across four eight-element dot products in fused gate/up projections. This speeds up batches with at least 129 positions per expert and a row count divisible by 32 while preserving the FP32 summation order.

- **R9700 long prompts.** For Q8 prefill batches of at least 512 tokens with GPU residuals, GPU routing and all six routes enabled, Hayase now counts routes on the GPU and reads the selections back in one or two transfers per layer. The shared expert runs while the CPU prepares the other experts. Near ties, weight normalization and the final sum retain their previous arithmetic.

- **Attention indexing.** On x86-64 HIP systems with AVX-512F, Hayase checks 64 scores at a time when shortlisting rows from long attention histories. The cutoff, handling of ties and order of selected rows are unchanged. Other CPUs keep the portable implementation.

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
