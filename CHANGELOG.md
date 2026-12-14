# Hayase changelog

[日本語](CHANGELOG_ja.md)

## Unreleased

- The R9700 default (`r9700.toml` and HIP `--config auto`) now uses six routed experts for long prefill. To keep the previous default, select `r9700-fast.toml` for four experts and WMMA. Users of the previous fast preset can switch to `r9700.toml`. The low-I/O preset is unchanged.

- GB10 and R9700 presets raise the GPU weight cache limit by 384 MiB. With a routing profile, Hayase preserves the previous per-layer allocation and pinned experts, then adds replaceable slots. Cache-dependent pruning may change outputs.

- DeepSeek V4.1 skips noncandidate blocks in four later index layers on long prompts and during generation, preserving the original ranking and tie order.

- DeepSeek V4.1 sizes compressed KV banks by compression ratio, saving 384 MiB of GPU memory at a 262,144-token context with FP16 KV.

- The server supports systemd readiness notifications, optional IP restrictions and health checks reporting context size and busy state. Waiting requests time out after 30 seconds with HTTP 429.

- The optional `server` feature adds `hayase-server` with OpenAI-compatible chat, SSE, function calls and separate reasoning and answer fields. It reuses matching system and tool prefixes across sessions and cancels inference on disconnect. Images require an external encoder. Existing CLI settings are unchanged.

- GB10 now shares KV conversions across four attention heads per warp for full eight-query batches with 64 heads and 33–256 keys.

- GB10 can process up to 36 cached expert uses in one Q8 batch during short requests and speculative verification. This reduces GPU launches while retaining the per-token summation order.

- With `--warm-expert-cache`, DSpark now loads its experts at startup when the allocated cache fits all of them. This moves disk reads out of the first generation at the cost of additional startup work. Timing reports include the number of preloaded draft experts and separate storage reads for prompt processing and decoding.

- The optional `configs/gb10-prefill.toml` preset keeps cached experts and filters SSD reads in multi-token prompt batches by rank and weight share. On four public 1,920-token inputs, prefill rose from 110.47 to 135.96 tok/s versus `gb10-fast.toml`. Mean KL rose from 0.2648 to 0.2718 over 512 positions. Outputs can change.

- GB10 shares Q8 and IQ expert weights across short batches, projects up to six output positions together and combines query and KV projections for selected draft lengths.

- GB10 now expands text embeddings into residual streams on the GPU. Decoding and draft verification avoid a host round trip of 100 KiB per token.

- On GB10, Hayase now counts reclaimable file cache when sizing the weight cache. This fixes startup failures with direct expert reads after large GGUF files have been read. Memory limits and configured headroom still apply.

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
