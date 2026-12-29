# DeepSeek V4.1 Flash expert profiles

Collect full prefill routes on a public corpus, then change the domain or export
format without rerunning the model. The raw JSON aggregates retain all six ranks
and the normalized gate share. Only the final ranking is used for placement.
The preset determines whether placement is fixed or updates during inference.

## R9700 recipe

Run from this directory with Python 3.11+ and a release HIP build. The model
and tokenizer must match DeepSeek V4.1 Flash 1214. This recipe targets the
UD-IQ2_XXS checkpoint, 32 GB VRAM and 128 GB RAM. It needs an idle GPU.

```sh
uv venv .local/venv --python 3.12
uv pip install --python .local/venv/bin/python -r requirements.txt
source .local/venv/bin/activate
python download.py
python prepare.py --seed 1214 --tokens 300000 --window 15000
run=.local/1214-300000-15000
python generate.py "$run" --hayase ../../target/release/hayase --model "$first_shard"
```

Set `first_shard` to the full path of the first model shard. The 1,800-second
timeout starts when Hayase launches. It excludes downloads and tokenization.
For a smaller trial, lower `--tokens` and change the directory accordingly.
Use a separate directory for each model or recipe. No service is stopped or
started. All inputs and generated files under `.local/` are ignored by Git.

The downloader checks SHA-256 digests from [sources.json](sources.json).
The public datasets are [LLM-jp coding](https://huggingface.co/datasets/llm-jp/Synthetic-JP-EN-Coding-Dataset)
(Apache-2.0, 45% of tokens), [Aratako creative writing](https://huggingface.co/datasets/Aratako/Japanese-Creative-Writing-39.6k)
(MIT, 30%) and [Aratako roleplay](https://huggingface.co/datasets/Aratako/Synthetic-JP-10-Turns-Roleplay-Dialogues-Nemotron-4-1k)
(Apache-2.0, 25%). The writing dataset may contain adult material.
The [tokenizer](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) is downloaded separately.

## Extend the 1214 profile to general instructions, arithmetic and summaries

Use the 300,000-token run above as the first component. To cover more tasks,
add seven independent 15,000-token windows and merge the raw route counts.
The additional samples come from the following public datasets. Revisions
and SHA-256 checksums are in [general.json](general.json).

| Source | Input selection | Tokens |
| --- | --- | ---: |
| [LLM-jp Magpie](https://huggingface.co/datasets/llm-jp/magpie-sft-v1.0) (Apache-2.0) | Japanese instructions and answers | 45,000 |
| [GSM8K](https://huggingface.co/datasets/openai/gsm8k) (MIT) | English arithmetic, main training split only | 30,000 |
| [LLM-jp Japanese Dolly](https://huggingface.co/datasets/llm-jp/databricks-dolly-15k-ja) (CC BY-SA 3.0) | Summarization only, with the instruction and context joined by a blank line | 30,000 |

```sh
python download.py --general
python prepare.py --general --seed 1214 --tokens 105000 --window 15000
add=.local/general-1214-105000-15000
python generate.py "$add" --hayase ../../target/release/hayase --model "$first_shard"
python convert.py merge "$run/master.json" "$add/master.json" .local/405k.json
python convert.py export .local/405k.json strp .local/405k.bin
python convert.py cold-map .local/405k.json .local/405k-cold.json --below-pct 0.25 \
    --group coding --group creative --group roleplay --group magpie --group math --group summary
```

Both runs use full routing with the same model and quantization. Each of the
405,000 tokens contributes six selections in each of 40 layers. The ranking
contains only expert IDs and their order. Derive both files from the master.
The ranking pools all tokens. The DSpark map weights the six domains equally
and contains 2,571 layer/expert pairs. To isolate placement in a comparison,
explicitly pass the same map file or `--dspark-cold-map none` for both runs.

Both GPU builds embed [this STRP file](../../src/models/deepseek41/hayase-1214.bin)
as `builtin:hayase-1214`. The shipped SHA-256 is
`fac817e79a5562c402a5ef49bc8d16dc26719b5a20dd718350f5074906585554`.
The HIP [embedded DSpark map](../../src/models/deepseek41/hayase-1214-cold.json)
has SHA-256 `48ef32a271b317e593b4d2a8b9d182a8e579322954963128c7e386000ee0c653`.
The R9700 presets resolve `paths.dspark_cold_map = "auto"` to
`builtin:hayase-1214` for the matching profile with DSpark, ranked routing,
six decode routes and no explicit rank/count filter. The resolved map
appears in `--print-config`. An explicit JSON path overrides automatic selection.
The input batches have SHA-256 digests
`ba8f903559b91ee97dae3dfb8ea3019abca5fb3b57ce013158bc332af02be7eb`
(300k) and `251b06cdd1a27444932bdc862567be2025f0934e205b8a382d9fbdb1b6d76784`
(105k). The original 300k run used the same 1214 checkpoint and recipe.
Changes to inference kernels can affect routing when regenerating statistics.
The collector explicitly uses `builtin:strata-ds` during prefill to keep the
starting placement independent of the output.

## GB10 placement for Flash 1214 UD-IQ1_S

The CUDA preset `configs/gb10-ud-iq1-s.toml` uses
[`builtin:hayase-1214-iq1-s`](../../src/models/deepseek41/hayase-1214-iq1-s.bin).
SHA-256 is `2ce0f6096a72d1ab74ab9870abb1bec95de2ec65ae8a9d3a40751bb5ca7658bf`. Placement uses the sum of normalized router
weights across the 405,000 tokens above. The ranking file contains only
the order of the 15,360 layer/expert pairs and its inverse. The DSpark verification policy is configured separately.

Build the CUDA CLI with `cargo build --locked --release --features cuda,deepseek-recipe --bin hayase`
from the repository root. Set the path to the first UD-IQ1_S shard in
`first_shard`. On an idle GB10, run the download and preparation steps
above to populate `run` and `add`. Skip the HIP collection commands.
Keep their `batch.jsonl` and `manifest.json` files in separate run
directories so other checkpoints' statistics stay intact.

```sh
mkdir -p .local/iq1s-original .local/iq1s-general
cp "$run/batch.jsonl" "$run/manifest.json" .local/iq1s-original/
cp "$add/batch.jsonl" "$add/manifest.json" .local/iq1s-general/
for dir in .local/iq1s-general .local/iq1s-original
do
  python generate.py "$dir" --recipe gb10-iq1-s \
    --hayase ../../target/release/hayase --model "$first_shard"
done
python convert.py merge .local/iq1s-original/master.json .local/iq1s-general/master.json .local/iq1s.json
python convert.py export .local/iq1s.json strp-share .local/iq1s.bin
python convert.py export .local/iq1s.json iq1s-steps .local/iq1s.steps
```

Each collection has a 2,100-second timeout. It enables Tensor Core prefill
with a 16,384-token chunk and a 98,500 MiB cache. The collector can read
uncached experts from disk and records all six choices in every layer.
The serving preset keeps all experts in memory, pruning some neurons
in less frequently used experts. It uses the [reduction order](../../src/models/deepseek41/hayase-1214-iq1-s.steps)
with SHA-256 `bea751c20a5d153f964cb82eccaeb3b656e5ea91a00e390aef3fdab479a4b442`.
For a retained fraction `p`, the placement heuristic estimates lost
contribution as `sum_of_router_weights * (1 - p**0.8)`. It orders
reductions by estimated additional loss per byte saved for the 1214
UD-IQ1_S tensor layout. The loader stops when the weights and the
expansion buffer fit. Each little-endian 16-bit entry stores
`layer * 384 + expert_id` in bits 0–14. Bit 15 selects one quarter
when set and one eighth when clear. An expert can appear twice.

## Sampling and interpretation

The original three datasets use the messages column. The additional datasets
use the conversations, question and answer, or instruction, context and
response fields. The sampler seeds the random generator once per run
and shuffles each source. Conversations are concatenated
within each domain and split into independent windows, so a window can start or
end mid-conversation. Each starts with BOS. Role markers, assistant end-of-thinking
and EOS count toward the budget. System and user messages count as prompt.
Assistant answers are prefilled from the dataset. These are offline frequencies,
not measured decode hits or DSpark verification traces. No answer is generated.
The coding tags use kana in the first question to identify Japanese, default to
English otherwise, and classify fenced code by language. Missing or ambiguous
language tags fall into other. Inspect the per-group token counts before using
rare subgroups for filtering.

The offline option `--expert-stats-out FILE` (TOML `paths.expert_stats_out`)
consumes one JSON object per line on stdin in batch mode. Each object has equal
length arrays `ids` (exact token IDs including BOS) and `groups` (integer labels
0–63). A line must fit one prefill chunk and the context. No BOS is added.
Use full routing without prompt skip, DSpark, streaming or ABL for the reference
recipe. The CLI still requires a positive max-tokens value. Progress is written
to stderr. The output is created only after every layer processed every position.

## Portable master and exports

For separate preparation and inference hosts, transfer batch.jsonl and manifest.json
together. Verify the batch SHA-256 against the manifest before running the command
in [generate.py](generate.py). Place stats.json next to the matching manifest.
The following commands require only the Python standard library.

```sh
python convert.py pack "$run" --model DeepSeek-V4.1-Flash-1214 --quantization UD-IQ2_XXS
python convert.py export "$run/master.json" strp "$run/mixed.bin"
python convert.py export "$run/master.json" counts "$run/expert_counts.txt"
python convert.py export "$run/master.json" csv "$run/answers.csv" --side answer
python convert.py export "$run/master.json" strp "$run/python.bin" --domain coding/ja/python
python convert.py export "$run/master.json" cold64 "$run/cold.local.json" --domain creative
python compare.py "$run/master.json" ../../src/models/deepseek41/strata/expert-profile.bin "$run/mixed.bin" --slots 1521 11844
python -m unittest
```

* `master.json` v1 contains the model, quantization, recipe and groups. A group
  holds a token denominator and a zero-based 40 × 384 array under `layers`.
  Each entry has `ranks` (six integer hit counts in router order) and `share`
  (sum of per-token weights divided by that token's sum of six weights).
  Frequency in percent is 100 × sum(ranks) / group.tokens. For each layer,
  the six rank totals must each equal group.tokens, as must the sum of shares
  within floating point tolerance. The shared expert is excluded.
* `--domain` selects a label prefix such as coding, coding/ja, creative or
  roleplay. `--side` selects prompt, answer or both. Combined counts are sums,
  so groups are weighted by their actual token counts.
* `strp` orders by total selections and writes [STRP v1](../../src/models/deepseek41/strata/README.md).
  Pass the file directly to Hayase with `--expert-profile PATH` for global
  placement. Use only with the same expert layout. STRP carries ranks only.
* `strp-share` uses the same format and orders by total normalized router
  weight. Both rankings break nonzero ties by layer, then expert ID,
  and interleave zero scores across layers.
* `counts` writes a layer ID and 384 space-separated hit counts on each line.
  For the older placement policy run
  `hayase --ds41-import-counts MODEL.gguf COUNTS.txt PROFILE.json`.
* `cold64` writes 64 least-used IDs per layer, breaking ties by higher ID.
  This is a separate optional approximation for `--dspark-cold-map`.
  Validate KL independently before changing it.
* `compare.py` reports top-set overlap and static in-sample coverage at the
  supplied slot counts. It does not simulate cache replacement. For speed and
  quality comparisons keep the same independent test inputs and filtering.

## Use one frequency threshold across layers

The `cold-map` command lists experts selected on fewer than 0.25% of tokens
by default. The rate counts a hit in any of the six router slots once per
token. An expert exactly at the threshold stays off the list. Each layer
can have a different number of listed experts, including zero.

```sh
python convert.py cold-map "$run/master.json" "$run/pooled.json" --below-pct 0.25
python convert.py cold-map "$run/master.json" "$run/equal.json" --below-pct 0.25 \
    --group coding --group creative --group roleplay
```

The first command pools all tokens. The second averages the three group
rates equally. Each `--group` pools one or more comma-separated domain
prefixes, such as `strata/chat,strata/questions`. Only the named groups
participate. They must be disjoint and present in the master. To include
the full Strata-DS corpus as a fourth group, use the merged master and
append `--group strata`.

Pass the resulting file to `--dspark-cold-map`. This optional filter can
change output. It does not set initial cache placement.

## Add the complete public Strata-DS input set

To add the [Strata-DS routing corpus](https://github.com/Jackwwg83/Strata-DS/tree/94130fa9f04a97f0851b659676d78071eadb0ed4/ds41/proto/corpus)
to a completed 300k run, process just the extra data. The downloader pins the two
JSONL files in [strata.json](strata.json). It does not download routing traces.
Use the same model, quantization and full prefill settings for both runs.

```sh
python download.py --strata
python prepare.py --strata
add=.local/strata-1214-15000
python generate.py "$add" --hayase ../../target/release/hayase --model "$first_shard"
mkdir -p .local/combined
python convert.py merge "$run/master.json" "$add/master.json" .local/combined/master.json
python convert.py export .local/combined/master.json strp .local/combined/mixed.bin
```

All 28 documents and six prompts are tokenized with the 1214 tokenizer. Raw
documents use an EOS separator. The six questions are inputs only. This recipe
keeps the full documents, including text beyond the original report's 4,096-token
limit. With 15,000-token windows the extra input is 102,446 tokens, giving
402,446 tokens overall. This will produce a different ranking from the original
Strata-DS traces. Merging preserves disjoint group labels, raw counts and both
recipes. Overlapping labels and mismatched model or quantization are rejected.

## NemoChonk decode placement on R9700

Use the official Nano checkpoint and a public calibration set. Set
`NC_DOMAINS` to a JSON object mapping domain names to text (at least 8192
Tekken tokens each). Run the following with the HIP SDK and the matching
`libnc_hip.so` on the library path.

```sh
export NC_MODEL=/path/to/NemoChonk-Nano-95B-A7B-Preview
export NC_DOMAINS=/path/to/domains.json
export HAYASE_NC_EXPERT_PROFILE=builtin:nc-nano HAYASE_NC_W2_COST=0
NC_COUNTS=decode.json cargo test --release --features nc-hip-server --lib nc_decode_profile -- --ignored --nocapture
python3 tools/expert-profile/nc_profile.py decode.json --slots 5058 >decode-profile.json
```

Each domain contributes four 512-token prefixes for calibration and one
held-out prefix from the last 1024 tokens. Each prefix is followed by up to
256 generated tokens. Counters reset after prefill and include every main
model route in the MTP verification window, including rejected candidates.
Only aggregate counts are saved. Scores are averaged equally across domains.
Omit `NC_COUNTS` to benchmark only held-out inputs without counting.

Set `HAYASE_NC_EXPERT_PROFILE=builtin:nc-nano-decode` for the bundled decode
table or supply the path to your own JSON. The HIP default is the
original prefill table (`builtin:nc-nano`) with `HAYASE_NC_W2_COST=0`,
which prioritizes W1. Set the profile to `none` for unranked placement
without exchanges. The slot count above is for reporting only.

With a profile and `--graph --mtp 2`, HIP considers a W1 exchange every
second verification window by default (`HAYASE_NC_SWAP_PERIOD=2`).
Set `HAYASE_NC_SWAP_PERIOD=0` to disable exchanges. Only layers with compact W1
matrices in both mapped RAM and VRAM participate. Counters decay every 32
windows. The placement persists across requests until the process exits.
An exchange requires at least 40% of the window's routes in that layer to
use RAM and a decayed hit count difference of at least three. A layer can
exchange at most one pair per window. The HIP compact W2 path automatically
shares sparse reads across two or three verification rows, independently
of the profile and the exchange policy.

### Fixed matrices on R9700

Rebuild the server and its matching `libnc_hip.so` together. The HIP loader
can replace selected matrices at startup. The original checkpoint stays
unchanged. The new representations are shared by prompt processing, ordinary
decode and verification. Routed experts keep their official MXFP4 weights.
HIP defaults to block LDLQ for Q/K/V/Z and Q8 for the head, shared experts and dense FFNs. The feedback
coefficients are bundled, so no calibration files are needed. These settings
can change token choices. Set both `HAYASE_NC_FIXED_Q4=0` and
`HAYASE_NC_HEAD_Q8=0` to restore lossless storage. Explicit legacy
`HAYASE_NC_LOW_BIT_DECODE=1` disables these defaults and is incompatible
with explicitly enabled fixed quantization.

* `HAYASE_NC_FIXED_Q4=1` searches scales for each 64 weights of the recurrent
  Q/K/V/Z projections. `rtn` rounds to nearest with an absolute-maximum scale.
  `ldlq` adds error feedback from public calibration inputs. The control
  projections (beta and decay) retain their lossless packing.
* `HAYASE_NC_HEAD_Q8=1` uses signed 8-bit weights with a scale per 128 values
  for the full vocabulary head and MTP shortlist.

The following commands use Bash and the same NC model and public domains as
above. Use a fresh calibration directory. Calibration processes the first
512 tokens from each domain. Each recurrent layer gets 48 independent
64-channel Gram blocks with 1% diagonal damping. The files contain the
strict upper feedback factors. Set both `HAYASE_NC_FIXED_Q4=ldlq` and
`NC_GRAM_DIR` to load these files instead of the bundled calibration.
To repack the factors for a build, run
`python3 tools/expert-profile/nc_feedback.py "$NC_GRAM_DIR" src/models/nemochonk/nano-ldlq.bin`.
The bundled factors use the six public domains from the NC profile,
with 512 tokens each. The packer stores FP32 values in layer order and
omits the zero lower triangles and diagonals.

```bash
nc_test() {
    cargo test --release --features nc-hip-server --lib "$1" -- --ignored --nocapture
}
unset HAYASE_NC_LOW_BIT_DECODE
export HAYASE_NC_FIXED_Q4=0 HAYASE_NC_HEAD_Q8=0 HAYASE_NC_EXTRA_Q8=0
export NC_GRAM_DIR="$PWD/nc-grams"
nc_test nc_fixed_calibrate
export NC_LEN=4096 NC_FIXED_REFERENCE="$PWD/nc-reference.bin"
NC_FIXED_SAVE=1 nc_test nc_long_bench
HAYASE_NC_FIXED_Q4=rtn nc_test nc_long_bench
HAYASE_NC_FIXED_Q4=1 nc_test nc_long_bench
HAYASE_NC_HEAD_Q8=1 nc_test nc_long_bench
HAYASE_NC_FIXED_Q4=ldlq HAYASE_NC_HEAD_Q8=1 nc_test nc_long_bench
```

The reference must be a new file. It stores greedy IDs and full logits
for four synthetic tasks (Japanese, Python, math and English). Each trial
feeds the same 64 reference tokens per task and compares the next-token
distributions over 262,144 entries. `FIXED all` reports mean KL(reference
|| trial) in nats and top-1 matches across 256 positions. This compares
the ordinary target path. The separate speed test uses MTP 2 and free
generation, so compare acceptance counts as well as tokens per second.
Remove `NC_FIXED_REFERENCE` from the environment for timing alone.
Use `HAYASE_NC_EXPERT_VRAM_MIB` to hold the W1 slot count constant and
check the slot count printed at startup. The loader budgets against
worst-case encoded sizes, so freed bytes and changes to the slot budget
can differ.

### Additional fixed Q8 matrices on R9700

Set `HAYASE_NC_EXTRA_Q8=all` to convert all six groups below at load time.
The provisional default is `shared,dense` when fixed Q4 or head Q8 is active.
Use `0` to disable additional conversions, or a comma-separated subset. Keep the same build of the binary and HIP
library. These settings can change generated tokens.

| Group | Additional 8-bit weights |
| --- | --- |
| shared | Shared expert W1 and W2 |
| dense | Dense FFN W1 and W2 |
| embedding | Token embedding, including MTP lookups |
| attention | Linear attention output and ordinary attention Q/K/V/O |
| moe | Projections into and out of the routed expert space |
| router | Expert selection matrix |

The source files, routed MXFP4 experts, draft-only matrices, indexer,
normalization, beta and decay are unchanged. Without `NC_Q8_GRAM_DIR`,
Q8 uses nearest rounding. To use 64-channel LDLQ feedback for the enabled
Q8 projections and output head, generate coefficients from the original
model once. Embedding lookup has no cross-channel input correlation to
correct and keeps nearest rounding. Use the public domains and the
`nc_test` function above. Keep the Q8 directory separate from Q4.

```bash
unset NC_GRAM_DIR HAYASE_NC_LOW_BIT_DECODE NC_FIXED_SAVE
export NC_Q8_GRAM_DIR="$PWD/nc-grams-q8"
HAYASE_NC_FIXED_Q4=0 HAYASE_NC_HEAD_Q8=0 HAYASE_NC_EXTRA_Q8=0 nc_test nc_fixed_calibrate
export HAYASE_NC_FIXED_Q4=ldlq HAYASE_NC_HEAD_Q8=1 HAYASE_NC_EXTRA_Q8=all
nc_test nc_long_bench
unset NC_Q8_GRAM_DIR
nc_test nc_long_bench
```

Unset both `NC_Q8_GRAM_DIR` and `HAYASE_NC_EXTRA_Q8` before creating
a new reference or calibrating Q4.

### R9700 prefill chunk size

With fixed Q4, Q8 head and both shared and dense FFNs in Q8, HIP first
budgets expert slots for a 2,048-token chunk. It then checks free VRAM
after loading the model. The automatic planner tries 16,384 tokens with
3,072 scratch pages, then up to 8,192 tokens with 2,048 pages, keeping
2 GiB free for expansion. If neither fits it retains the original limit.
Contexts shorter than 16,384 skip the largest option.

For chunks above 2,048 tokens, only expert inputs, routes, activations and
partial sums span the whole chunk. Attention, dense projections and MTP
reuse smaller workspaces. Compared with a 3,072-token chunk using 3,072
scratch pages, a 16,384-token chunk needs about 468 MiB more for residual
streams and token IDs. Use `HAYASE_NC_PREFILL_CHUNK=2048` to disable the
new layout. Explicit sizes (256, 512, 1024, 2048 or 4096) are still applied
before expert placement and can change the number of resident matrices.

### R9700 Nano W2 matrix instructions

R9700 uses WMMA by default for the routed experts' output projection
during wide prompt processing. Set `HAYASE_NC_W2_WMMA=0` before startup
to restore the sparse kernel. Hayase also uses the sparse kernel if the
W2 scales cannot be compacted or tensor prefill is disabled.
WMMA rounds intermediate activations to BF16 and accumulates in FP32.
It does not rewrite model files. The different rounding can change the
generated tokens even though the decode kernels are unchanged.

To check the HIP kernels without loading the model, run from the repo root:

```sh
hipcc -O3 -std=c++17 --offload-arch=gfx1201 -fgpu-default-stream=per-thread \
  -x hip tools/nc_r9700_routes.hip -o /tmp/nc_r9700_routes
/tmp/nc_r9700_routes
```

The prompt test uses exactly representable inputs and bounded scales to
check the lane and route mappings, including partial groups. To measure
rounding effects with real weights, compare logits after long prompts.
Short prompts may bypass the wide path altogether.
