# Hayase changelog

[日本語](CHANGELOG_ja.md)

## Unreleased

- **R9700** spends less time on IQ expert calculations during generation by reusing inputs and precomputing sign masks. Input reuse alone raised decode throughput from 40.73 to 40.83 tok/s across 27 synthetic tests, with identical output in every case.
- **Dual SSDs** now recover more quickly when an outdated speed estimate sends most expert reads to one drive. On R9700 with the dynamic expert cache and drive speed estimates reset for each of 15 synthetic prompts, total prefill time fell from 41.30 to 40.80 seconds. Output was identical.

## 0.2.2 (2026-12-14)

- **Long prompts and generation.** Hayase reduces GPU synchronization on R9700 and GB10. On R9700, it also batches DSpark verification and prefetches Engram data. In a synthetic test with 3,000-token prompts, prefetching reduced average prefill time from 9.85 to 9.44 seconds.
- **Faster startup.** R9700 can load experts from 2 SSDs in parallel with direct I/O and `--expert-mirror`. Startup time fell from 65.79 to 58.78 seconds in a dual-SSD test.
- **Preset comparisons.** The optional `teacher-bench` feature lets you compare prefill and decode speeds alongside KL divergence from a reference model. See the [benchmark results](README.md#preset-benchmarks).
- **HIP default.** Hayase now defaults to `HSA_ENABLE_MWAITX=0` to reduce CPU wait latency. This may increase power use. Set `HSA_ENABLE_MWAITX=1` to restore power-saving behavior.
