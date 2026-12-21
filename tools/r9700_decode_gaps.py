r"""Account for GPU activity between first SSE output and DONE, turn by turn.

Use session_bench.py --timeline, a rocprofv3 kernel CSV, and either a copy
CSV or a text file with one completed DMA interval per line (start_ns end_ns).
Optional SSD waits use the same format. All clocks must be CLOCK_MONOTONIC
nanoseconds from one run. Supply the actual total output count, not the SSE
event count. A gap means no recorded GPU work. It is not a VRAM bus counter.
Use --stages with stderr from tools/r9700_instrument.py --handoffs for
overlap by CPU stage. The stages can overlap, so do not add their times.

Example:
  python3 tools/r9700_decode_gaps.py turns.jsonl kernel_trace.csv \
      --dma completed.txt --waits ssd_waits.txt --tokens 1920
"""
import argparse
from collections import Counter
import json
from pathlib import Path

from r9700_profile import host_spans, rows, summarize


def intervals(path):
    with path.open() as f:
        for line in f:
            a, b = map(int, line.split())
            if not 0 <= a <= b:
                raise ValueError(f"invalid interval in {path}")
            if a < b:
                yield a, b


def csv_intervals(path, kernels=False):
    for row in rows(path):
        name = row["Kernel_Name"] if kernels else ""
        kind = "dma"
        if kernels:
            kind = "runtime" if name.startswith("__amd_rocclr_") or "copyBuffer" in name else "kernel"
        a, b = int(row["Start_Timestamp"]), int(row["End_Timestamp"])
        if not 0 <= a <= b:
            raise ValueError(f"invalid timestamp in {path}")
        if a < b:
            yield a, b, kind, ""


def report(turns, spans, waits, tokens, stages=None):
    if tokens <= 0:
        raise ValueError("positive output token count required")
    host = [(a, b, "finish_expert_read") for a, b in waits] if waits is not None else []
    if stages is not None:
        if waits is not None:
            raise ValueError("use one source for SSD wait intervals")
        host = list(stages)
        if not host:
            raise ValueError("missing RDT host intervals")
    measured_wait = waits is not None or any(name == "finish_expert_read" for _, _, name in host)
    stage_gaps = Counter()
    previous = 0
    results = []
    totals = Counter()
    for turn in turns:
        if not turn.get("chunks_ns"):
            raise ValueError("missing first SSE output in timeline")
        chunks = turn["chunks_ns"]
        start, end = chunks[0], turn["end_ns"]
        if not previous <= start < end or chunks[-1] > end or any(
                b < a for a, b in zip(chunks, chunks[1:])):
            raise ValueError("empty, overlapping or unordered decode windows")
        previous = end
        data = summarize(spans, start, end, host)
        if not data["calls"]["kernel"] or not data["calls"]["dma"]:
            raise ValueError("missing kernel or DMA activity in decode window, check clocks")
        parts = data["exclusive_ms"]
        gaps = data["gpu_gaps"]
        values = dict(
            window=data["window_ms"],
            kernel=sum(v for k, v in parts.items() if "kernel" in k),
            dma=sum(v for k, v in parts.items() if "dma" in k),
            overlap=sum(v for k, v in parts.items() if "dma" in k and "kernel" in k),
            dma_without_kernel=sum(v for k, v in parts.items() if "dma" in k and "kernel" not in k),
            kernel_without_dma=sum(v for k, v in parts.items() if "kernel" in k and "dma" not in k),
            runtime_only=parts.get("runtime", 0),
            gap=gaps["total_ms"],
            gap_over_1ms=gaps["over_1ms"]["total_ms"],
        )
        if stages is not None:
            stage_gaps.update(gaps.get("host_overlap_ms", {}))
        if measured_wait:
            values["gap_in_ssd_wait"] = gaps["expert_wait_overlap_ms"] or 0
            values["gap_outside_ssd_wait"] = values["gap"] - values["gap_in_ssd_wait"]
            values["gap_over_1ms_in_ssd_wait"] = gaps["over_1ms"]["expert_wait_overlap_ms"] or 0
        results.append(values)
        totals.update(values)
    if not results:
        raise ValueError("no turns in timeline")
    result = dict(tokens=tokens, turns_ms=results,
                  ms_per_token={k: v / tokens for k, v in totals.items()})
    if stages is not None:
        result["gap_by_stage_ms_per_token"] = {k: v / tokens for k, v in stage_gaps.items()}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("timeline", type=Path)
    parser.add_argument("kernels", type=Path)
    copies = parser.add_mutually_exclusive_group(required=True)
    copies.add_argument("--copies", type=Path)
    copies.add_argument("--dma", type=Path)
    host = parser.add_mutually_exclusive_group()
    host.add_argument("--waits", type=Path)
    host.add_argument("--stages", type=Path)
    parser.add_argument("--tokens", type=int, required=True)
    args = parser.parse_args()
    with args.timeline.open() as f:
        turns = [row for row in map(json.loads, f) if "turn" in row]
    spans = list(csv_intervals(args.kernels, kernels=True))
    if args.copies:
        spans.extend(csv_intervals(args.copies))
    else:
        spans.extend((a, b, "dma", "") for a, b in intervals(args.dma))
    waits = intervals(args.waits) if args.waits else None
    stages = None
    if args.stages:
        with args.stages.open() as f:
            stages = list(host_spans(f))
    print(json.dumps(report(turns, spans, waits, args.tokens, stages), indent=2))


if __name__ == "__main__":
    main()
