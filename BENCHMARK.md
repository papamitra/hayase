# DeepSeek V4.1 Flash 1214 benchmarks

Measured on 2026-12-16 with Hayase `40a69a4`. The tables cover single-stream inference with a loaded model, a warmed expert cache and **no KV reuse**. Rates include storage waits.

**Partial run.** Testing stopped early to restore both services. We use the first 20 measured requests from trial 1 that completed on all four configurations, in the same order. Each length has 10 prompts per configuration. All 80 responses reached the 256-token limit. The other completed requests are excluded to keep the comparison paired. There are no repeat trials in these tables. This run did not measure KL, cold-start API latency or conversation continuation.

## Throughput

All rates are in tokens per second. Decode starts after the specified prompt length. [Per-request counters](benchmarks/1214-40a69a4.csv) include timing, storage reads and draft acceptance.

| GPU | Quantization | Preset | PP 4K | PP 32K | Decode after 4K | Decode after 32K |
|---|---|---|---:|---:|---:|---:|
| R9700 | UD-IQ2_XXS | **Default** | 596.82 | 1,014.57 | 37.24 | 34.66 |
| R9700 | UD-IQ2_XXS | Quality | 274.93 | 283.69 | 17.66 | 17.10 |
| GB10 | UD-IQ1_M | **Default** | 273.58 | 376.80 | 18.69 | 18.25 |
| GB10 | UD-IQ1_M | Quality | 123.88 | 124.21 | 11.41 | 11.11 |

## Time to first prediction and storage reads

The first prediction is timed inside the engine from the start of the batch request after ID parsing. Medians exclude model loading, tokenization, HTTP and streaming. A client may wait longer for visible text. Read volumes use process-level Linux storage counters and include reads beyond expert weights. Overlapped reads can span phase boundaries.

| GPU | Preset | Input | Median first prediction (s) | Prefill GiB/request | Decode MiB/token |
|---|---|---:|---:|---:|---:|
| R9700 | Default | 4K | 6.89 | 8.03 | 17.78 |
| R9700 | Default | 32K | 32.38 | 16.46 | 19.64 |
| R9700 | Quality | 4K | 14.90 | 9.05 | 80.24 |
| R9700 | Quality | 32K | 115.42 | 32.86 | 84.63 |
| GB10 | Default | 4K | 14.97 | 8.45 | 40.75 |
| GB10 | Default | 32K | 87.30 | 15.56 | 42.92 |
| GB10 | Quality | 4K | 33.22 | 19.63 | 39.96 |
| GB10 | Quality | 32K | 263.08 | 33.39 | 44.55 |

## How to read the results

A row describes one complete system. The GPUs use different quantizations, memory layouts and storage paths. Compare presets within a system. A difference between systems cannot be attributed to GPU speed alone.

- **R9700** uses a Ryzen 5 7500F, 128 GB RAM, 32 GB VRAM, HIP and [UD-IQ2_XXS](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/tree/main/UD-IQ2_XXS). Only one model SSD was used. The default keeps six routes in the prefill layers it computes. Decode and draft verification may omit disk experts based on local coverage and rank. Quality sets `tail_skip_w = 0`, including for HIP.
- **GB10** uses 128 GB unified memory, CUDA and [UD-IQ1_M](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/tree/main/UD-IQ1_M) on one SSD. Both presets retain all six expert routes. The default populates its expert cache at startup.
- Both defaults enable `prompt_skip` and `skip_interior`. On long inputs the engine can skip eligible upper-layer work in intermediate chunks. PP counts the original input tokens. A higher PP rate on a longer prompt can reflect work skipped as well as better batching.
- Quality runs without DSpark or prompt skipping. It retains the quantized model and Q8 arithmetic. Switching presets changes several settings together, so the difference in speed does not isolate the effect of speculation.

| System | Preset | Prefill chunk | GPU cache budget (MiB) | Host expert budget (MiB) | DSpark width / confidence | io_uring |
|---|---|---:|---:|---:|---|---|
| R9700 | [Default](configs/r9700.toml) | 16,384 | 22,080 | 100,352 | 4 / 0.45 | On |
| R9700 | [Quality](configs/r9700-quality.toml) | 8,192 | 24,640 | 100,352 | Off | On |
| GB10 | [Default](configs/gb10.toml) | 4,096 | 97,100 | — | 5 / 0.50 | Off |
| GB10 | [Quality](configs/gb10-quality.toml) | 512 | 97,100 | — | Off | Off |

## Workload and timing

The measurement build also included an isolated teacher reader for a planned KL test. The timing runs never invoked it. The commands below omit that reader.

The [input generator](tools/benchmark_1214.py) builds three tasks in each of six categories at each length. The synthetic records use repeated structures with different values. Dialogue is a transcript inside a user message. These inputs can favor predictable completions. The two lengths use different records. The same token IDs and ordering were used on both systems and for both presets.

Each configuration starts a new process. One unrelated 508-token request warms the engine and is excluded. The first 20 shuffled prompts cover four Rust reviews or coding tasks, four Japanese dialogue tasks and three each for Python, English reports, Japanese reports and reasoning. The category mix differs by length. The expert cache persists within a trial. KV state resets for every request. The OS page cache was left alone. Existing machine-specific expert placement profiles were reused. No profile was trained on these new batches.

- One request at a time, greedy, thinking off, original BOS, no ABL1, up to 256 new tokens. Default uses the Flash 1214 DSpark Q2K-Q4K draft. Early EOS is allowed.
- **PP** divides total prompt tokens including BOS by summed `prefill_ns` in seconds. This includes the first prediction and storage stalls. It excludes loading, tokenization, prompt serialization and network overhead.
- **Decode** divides the sum of `max(generated_tokens - 1, 0)` by summed `decode_ns` in seconds. This includes drafting, verification, failed proposals and SSD stalls. Only committed tokens count. Draft proposals do not increase the numerator.
- Each throughput cell pools 10 requests. PP divides 40,960 or 327,680 tokens by total prefill time. Decode divides 2,550 tokens by total decode time. Decode MiB/token uses the same denominator.

## Reproducing throughput

Use Python 3.11 or newer. Set `GPU` to `r9700` or `gb10` and `BACKEND` to `hip` or `cuda`. Set `MODEL`, `TOKENIZER`, `PROFILE` and `DRAFT` to the first GGUF shard, tokenizer.json, expert placement JSON and draft GGUF. The cache profile, kernel, driver and background I/O can affect results.

```bash
cargo build --release --locked --target-dir target --features "$BACKEND,deepseek-recipe" --bin hayase --bin hayase-server
bin=target/release/hayase
python3 tools/benchmark_1214.py "$bin" "$TOKENIZER" inputs
for trial in 0; do
  for suffix in "" -quality; do
    args=(--config "configs/$GPU$suffix.toml" --model "$MODEL" --expert-profile "$PROFILE")
    if [[ -z "$suffix" ]]; then args+=(--dspark "$DRAFT"); fi
    head -n 21 "inputs/$trial.ids" | "$bin" "${args[@]}" --max-tokens 256 --timing \
      > /dev/null 2> "$GPU$suffix.$trial.log"
  done
done
```

Take the `data` object of each `summary` event in the timing log. Match request numbers starting at 1 to the corresponding JSON order file. Drop only request 1. Check 10 rows at each length. The generator writes three candidate orders. The checksum below covers the full first batch before taking its first 21 lines.

| Trial | Shuffle seed | SHA-256 of ID batch including warm-up |
|---|---:|---|
| 1 | 1214 | `8bf01283a25dff568b6a722e10d5d63e21bf266b6054c69e2f4ef0c6b1d7ab80` |
