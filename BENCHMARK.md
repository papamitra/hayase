# DeepSeek V4.1 Flash 1214 benchmarks

## Six-turn streaming sessions

GB10 was measured on 2026-12-17 at `bea611a`. R9700 results are unchanged from 2026-12-16 at `3652bf9`. The R9700 runs predate the bundled Strata-DS placement and the change to width 3 and confidence 0.55 for Default. They did not use an external DSpark cold map. The tables and CSV retain the names used for those runs. Fast was removed from both GPUs after these measurements. **GB10 Tuned is now the default.** The GB10 Default rows describe the previous six-route preset. This test estimates the cumulative output speed shown in the dsh chat footer. It uses the Hayase OpenAI-compatible API over loopback. The client imitates the timing of dsh 0.3.0-rc.1. The test ran once per configuration with synthetic requests, without the dsh application, external tools or a user workspace.

| GPU | Configuration | Turns | Output tokens | First prefill (tok/s) | Session TPS (tok/s) | Per-turn range | DSpark acceptance |
|---|---|---:|---:|---:|---:|---:|---:|
| R9700 | Default | 6 | 1,920 | 565.9 | **28.39** | 25.44–33.17 | 47.2% |
| R9700 | Fast | 6 | 1,920 | 649.6 | **28.72** | 26.05–32.73 | 42.1% |
| GB10 | Default | 6 | 1,920 | 269.2 | **17.80** | 16.09–19.34 | 63.6% |
| GB10 | Fast | 6 | 1,920 | 182.0 | **19.45** | 18.54–22.45 | 54.7% |
| GB10 | Tuned | 6 | 1,920 | 270.9 | **25.43** | 23.99–29.60 | 57.3% |

**Session TPS** is the sum of API completion tokens divided by the sum of the six streaming intervals. Each interval starts at the first nonempty reasoning or answer delta and ends at the SSE `[DONE]` event. The first token counts in the numerator. This includes thinking, client-side stream handling and any SSD stalls during generation. It excludes the initial wait on each request and time between requests. A capped turn may end before an answer is complete.

The range shows the slowest and fastest turn in each session. PP measures only the first prompt, from the start of engine prefill through the first prediction and prefix checkpoint. DSpark acceptance is the total accepted draft tokens divided by total proposed tokens. See [per-turn timings and counters](benchmarks/session-1214.csv).

Each first prompt had 4,090 tokens. All 30 turns reached the output cap. Every follow-up reused some KV state. The times below run from sending a request to receiving the first reasoning or answer delta. The last column includes all follow-up turns, including the larger simulated test report.

| GPU | Configuration | First turn (s) | Median of turns 2–6 (s) |
|---|---|---:|---:|
| R9700 | Default | 7.23 | 2.55 |
| R9700 | Fast | 6.30 | 1.97 |
| GB10 | Default | 15.20 | 2.56 |
| GB10 | Fast | 22.48 | 2.40 |
| GB10 | Tuned | 15.10 | 2.52 |

On GB10, including the initial wait on every turn gives **13.65 tok/s** for Default, **13.83 tok/s** for Fast and **17.87 tok/s** for Tuned. This divides total output by the sum of `first_ns + decode_ns` across all six requests. Model loading and time between turns are excluded.

### Conditions

- Each configuration ran in a fresh server. The first turn counts and there was no warm-up. The default and fast presets used the same hardware, model files and placement profiles as the independent prompts below. Both used the DSpark Q2K-Q4K draft and their shipped routing settings.
- GB10 Tuned used the previous default with the six additional flags below. The current [gb10.toml](configs/gb10.toml) includes these settings. It enables io_uring, shared Gumbel sampling and Q4 copies for short projections. It can skip SSD reads at 15% coverage and caps routed experts at five during decode and verification. These settings can change the output and reduce accuracy.
- One conversation per server with KV reuse enabled. The six turns cover project orientation, design, Python implementation, a simulated test failure, a CLI extension and a follow-up question. The failure report is synthetic. The client did not execute generated code.
- Each configuration received the same system message and user inputs. Prior responses were passed back to the model in memory. Histories can vary between runs. The template can omit prior thinking, so the reused prefix can be shorter than the previous prompt.
- Official Jinja template, original BOS, thinking on (auto), custom sampling with default temperature and top-p of 1.0, seed 1214 through 1219, ABL1 disabled. The output limits were 128, 256, 512, 256, 512 and 256 tokens. Reaching a limit can interrupt reasoning or an answer. The benchmark does not score correctness.

### Reproduction

For the commands below, use the preset files from the measured commit for each GPU. On a current checkout, run GB10 Tuned with `--config configs/gb10.toml` and no extra tuning flags. To reproduce the older GB10 Default settings, add `--no-io-uring --no-dspark-gumbel --no-compact-q4 --ssd-tail-keep 0 --ssd-skip-coverage-pct 0 --decode-experts 6`.

Run from the repository root with the variables described under [Reproducing throughput](#reproducing-throughput). The template file `chat_template.jinja` must be beside the tokenizer. The optional [counter patch](benchmarks/session-counters.patch) adds prefill time and draft counters to stderr in a disposable build. The API timing works without it. Both builds included the counter patch. To collect those counters, apply it with `git apply benchmarks/session-counters.patch` before building in a disposable checkout.

```bash
cargo build --release --locked --target-dir target --features "$BACKEND,deepseek-recipe" --bin hayase --bin hayase-server
python3 tools/session_bench.py --prepare "$TOKENIZER" session-inputs.json
for suffix in "" -fast; do
  test -f "configs/$GPU$suffix.toml" || continue
  python3 tools/session_bench.py "$TOKENIZER" session-inputs.json \
    --config "configs/$GPU$suffix.toml" --model "$MODEL" \
    --expert-profile "$PROFILE" --dspark "$DRAFT"
done

if [ "$GPU" = gb10 ]; then
  python3 tools/session_bench.py "$TOKENIZER" session-inputs.json \
    --config configs/gb10.toml --model "$MODEL" \
    --expert-profile "$PROFILE" --dspark "$DRAFT" \
    --io-uring --dspark-gumbel --compact-q4 \
    --ssd-tail-keep 1 --ssd-skip-coverage-pct 15 --decode-experts 5
fi
```

The [client](tools/session_bench.py) prints startup time separately and then one JSON timing record per turn. Compute `1e9 * sum(output) / sum(decode_ns)`. The six user inputs have SHA-256 `5cf7bb5731add12c29a9c64cc1e5e4b738cf8ab5abd7a286d03616635fe8c9fa`.

## Independent prompts without KV reuse

Measured on 2026-12-16 with Hayase `40a69a4`. Use that revision’s presets for this historical comparison. The following tables cover single-stream inference with a loaded model, a warmed expert cache and **no KV reuse**. Rates include storage waits.

**Partial run.** Testing stopped early to restore both services. We use the first 20 measured requests from trial 1 that completed on all four configurations, in the same order. Each length has 10 prompts per configuration. All 80 responses reached the 256-token limit. The other completed requests are excluded to keep the comparison paired. There are no repeat trials in these tables. This run did not measure KL, cold-start API latency or conversation continuation.

### Throughput

All rates are in tokens per second. Decode starts after the specified prompt length. [Per-request counters](benchmarks/1214-40a69a4.csv) include timing, storage reads and draft acceptance.

| GPU | Quantization | Preset | PP 4K | PP 32K | Decode after 4K | Decode after 32K |
|---|---|---|---:|---:|---:|---:|
| R9700 | UD-IQ2_XXS | **Default** | 596.82 | 1,014.57 | 37.24 | 34.66 |
| R9700 | UD-IQ2_XXS | Quality | 274.93 | 283.69 | 17.66 | 17.10 |
| GB10 | UD-IQ1_M | **Default** | 273.58 | 376.80 | 18.69 | 18.25 |
| GB10 | UD-IQ1_M | Quality | 123.88 | 124.21 | 11.41 | 11.11 |

### Time to first prediction and storage reads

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

### How to read the results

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

### Workload and timing

The measurement build also included an isolated teacher reader for a planned KL test. The timing runs never invoked it. The commands below omit that reader.

The [input generator](tools/benchmark_1214.py) builds three tasks in each of six categories at each length. The synthetic records use repeated structures with different values. Dialogue is a transcript inside a user message. These inputs can favor predictable completions. The two lengths use different records. The same token IDs and ordering were used on both systems and for both presets.

Each configuration starts a new process. One unrelated 508-token request warms the engine and is excluded. The first 20 shuffled prompts cover four Rust reviews or coding tasks, four Japanese dialogue tasks and three each for Python, English reports, Japanese reports and reasoning. The category mix differs by length. The expert cache persists within a trial. KV state resets for every request. The OS page cache was left alone. Existing machine-specific expert placement profiles were reused. No profile was trained on these new batches.

- One request at a time, greedy, thinking off, original BOS, no ABL1, up to 256 new tokens. Default uses the Flash 1214 DSpark Q2K-Q4K draft. Early EOS is allowed.
- **PP** divides total prompt tokens including BOS by summed `prefill_ns` in seconds. This includes the first prediction and storage stalls. It excludes loading, tokenization, prompt serialization and network overhead.
- **Decode** divides the sum of `max(generated_tokens - 1, 0)` by summed `decode_ns` in seconds. This includes drafting, verification, failed proposals and SSD stalls. Only committed tokens count. Draft proposals do not increase the numerator.
- Each throughput cell pools 10 requests. PP divides 40,960 or 327,680 tokens by total prefill time. Decode divides 2,550 tokens by total decode time. Decode MiB/token uses the same denominator.

### Reproducing throughput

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
