# Hayase changelog

[日本語](CHANGELOG_ja.md)

## Unreleased

- **Long prompts** benefit from faster attention on R9700. Both platforms also speed up index selection and reduce sorting time by counting how many tokens each expert receives. In a test of the R9700 attention change alone, combined prefill throughput for 7,000- and 7,001-token synthetic prompts rose from 606 to 614 tok/s with identical output.
- **R9700** reuses expert weights across prompt tokens and keeps text embeddings on the GPU during decoding and draft verification, avoiding 100 KiB of transfers per token. With dual SSDs, a test of weight sharing reduced total prefill time from 40.74 to 40.53 seconds across 15 synthetic prompts. All outputs matched. The baseline included a 51 ms GPU queue eviction.
- **Dual SSDs** now recover more quickly when an outdated speed estimate sends most expert reads to one drive. On R9700 with the dynamic expert cache and drive speed estimates reset for each of 15 synthetic prompts, total prefill time fell from 41.30 to 40.80 seconds. Output was identical.
- **Speculative decoding** on R9700 combines query and KV projections and reduces memory stalls when computing residual coefficients. For short verification batches, it also uses a lookup table to unpack IQ2_S signs. In 15 paired tests with synthetic prompts, the residual change alone raised decode throughput from 42.75 to 43.09 tok/s with identical output.
- **DSpark** reuses CPU buffers and normalizes multiple rows together. On R9700, the faster Markov projection cut total draft time from 2.712 to 2.624 seconds across 15 synthetic prompts. Proposed tokens, confidence scores and generated output matched.

## 0.2.2 (2026-12-14)

- **Long prompts and generation.** Hayase reduces GPU synchronization on R9700 and GB10. On R9700, it also batches DSpark verification and prefetches Engram data. In a synthetic test with 3,000-token prompts, prefetching reduced average prefill time from 9.85 to 9.44 seconds.
- **Faster startup.** R9700 can load experts from 2 SSDs in parallel with direct I/O and `--expert-mirror`. Startup time fell from 65.79 to 58.78 seconds in a dual-SSD test.
- **Preset comparisons.** The optional `teacher-bench` feature lets you compare prefill and decode speeds alongside KL divergence from a reference model. See the [benchmark results](README.md#preset-benchmarks).
- **HIP default.** Hayase now defaults to `HSA_ENABLE_MWAITX=0` to reduce CPU wait latency. This may increase power use. Set `HSA_ENABLE_MWAITX=1` to restore power-saving behavior.
