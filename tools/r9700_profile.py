"""Summarize rocprofv3 timeline or counter CSVs for one offline GPU job.

Use a dedicated directory per run. Capture separately, with synthetic inputs only:
  rocprofv3 --kernel-trace --memory-copy-trace -f csv -o pftrace -d timeline -- APP ...
  rocprofv3 --pmc SQ_WAVES SQ_BUSY_CYCLES GRBM_COUNT GRBM_GUI_ACTIVE -f csv -d pmc -- APP ...
  python3 tools/r9700_profile.py timeline --timing run.log
  python3 tools/r9700_profile.py pmc

The optional --timing is Hayase --timing stderr for a SINGLE request. The
decode window is estimated by counting back from the last GPU event. Do
not compare instrumented wall time to production throughput. DMA durations
are not byte counts. GL2C requests do not directly measure VRAM traffic.
"""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path


def rows(path):
    with path.open(newline="") as f:
        yield from csv.DictReader(f)


def timeline(kernels, copies, duration, host=()):
    spans = []
    for item in rows(kernels):
        name = item["Kernel_Name"]
        kind = "runtime" if name.startswith("__amd_rocclr_") else "kernel"
        spans.append((int(item["Start_Timestamp"]), int(item["End_Timestamp"]), kind, name))
    for item in rows(copies) if copies else ():
        kind = "h2d" if item["Direction"] == "MEMORY_COPY_HOST_TO_DEVICE" else "other_copy"
        spans.append((int(item["Start_Timestamp"]), int(item["End_Timestamp"]), kind, ""))
    end = max(b for _, b, _, _ in spans)
    start = min(a for a, _, _, _ in spans) if duration is None else end - duration
    if end <= start:
        raise ValueError("Empty time window")
    return summarize(spans, start, end, host)


def summarize(spans, start, end, host=()):
    # Sweep interval edges to avoid counting concurrent dispatches twice.
    events = []
    calls, kernels = Counter(), Counter()
    for a, b, kind, name in spans:
        a, b = max(start, a), min(end, b)
        if b <= a:
            continue
        calls[kind] += 1
        events.extend(((a, kind, 1), (b, kind, -1)))
        if kind == "kernel":
            kernels[name] += b - a
    # Optional CPU intervals in CLOCK_MONOTONIC ns. They describe overlap,
    # not causality. Never change GPU bucket names or count nested CPU spans twice.
    for a, b, name in host:
        a, b = max(start, a), min(end, b)
        if b > a:
            events.extend(((a, "cpu:" + name, 1), (b, "cpu:" + name, -1)))
    active = Counter()
    stages = Counter()
    kernel_only = Counter()
    buckets = Counter()
    gaps = []
    # Optimistic bound, keeping measured busy durations fixed. Each phase
    # ends when the host knows the routes. These are host boundaries, not
    # GPU fences. A transfer moved across phases invalidates this estimate.
    phase_kernel = phase_copy = phase_floor = boundaries = 0
    kernel_end = start
    idle = []
    gap_start = start
    prev = start
    for at, kind, delta in sorted(events):
        label = "+".join(sorted(k for k, v in active.items() if v)) or "no_traced_work"
        buckets[label] += at - prev
        if active["kernel"]:
            phase_kernel += at - prev
        if active["h2d"]:
            phase_copy += at - prev
        if delta == -1 and kind in ("cpu:route_batch", "cpu:route_experts"):
            phase_floor += max(phase_kernel - phase_copy, 0)
            boundaries += 1
            phase_kernel = phase_copy = 0
        if active["kernel"] and not active["h2d"]:
            phase = "+".join(sorted(k for k, v in stages.items() if v)) or "outside"
            kernel_only[phase] += at - prev
        if kind.startswith("cpu:"):
            stages[kind[4:]] += delta
            prev = at
            continue
        if kind == "kernel":
            if not active[kind] and at > kernel_end:
                idle.append(at - kernel_end)
            if active[kind] + delta == 0:
                kernel_end = at
        if kind == "h2d":
            if not active[kind] and at > gap_start:
                gaps.append(at - gap_start)
            if active[kind] + delta == 0:
                gap_start = at
        active[kind] += delta
        prev = at
    buckets["no_traced_work"] += end - prev
    if gap_start < end:
        gaps.append(end - gap_start)
    if kernel_end < end:
        idle.append(end - kernel_end)
    # No inference kernels running. DMA may still run and kernel execution
    # does not imply that a VRAM read was issued during every cycle.
    kernel_gaps = dict(total_ms=sum(idle) / 1e6, count=len(idle),
                       max_ms=max(idle, default=0) / 1e6,
                       over_1ms_ms=sum(x for x in idle if x > 1_000_000) / 1e6)
    gaps.sort()
    gap_stats = None
    if calls["h2d"]:
        # Includes partial gaps at the edges of the selected window.
        gap_stats = dict(count=len(gaps), total_ms=sum(gaps) / 1e6,
                         kernel_ms=sum(v for k, v in buckets.items()
                                       if "kernel" in k and "h2d" not in k) / 1e6,
                         no_traced_work_ms=buckets["no_traced_work"] / 1e6,
                         p95_us=gaps[(95 * len(gaps) - 1) // 100] / 1e3 if gaps else 0,
                         max_ms=max(gaps, default=0) / 1e6,
                         over_1ms_ms=sum(g for g in gaps if g > 1_000_000) / 1e6)
    h2d = sum(t for k, t in buckets.items() if "h2d" in k)
    phase_floor += max(phase_kernel - phase_copy, 0)
    if gap_stats and boundaries:
        gap_stats["route_boundaries"] = boundaries
        gap_stats["fixed_phase_kernel_only_floor_ms"] = phase_floor / 1e6
    overlap = sum(t for k, t in buckets.items() if "h2d" in k and "kernel" in k)
    return dict(window_ms=(end - start) / 1e6, calls=calls, kernel_gaps=kernel_gaps,
                kernel_without_h2d_ms={k: v / 1e6 for k, v in kernel_only.items() if v},
                exclusive_ms={k: round(v / 1e6, 3) for k, v in buckets.items() if v},
                h2d_gaps=gap_stats, h2d_ms=h2d / 1e6, h2d_with_kernel_ms=overlap / 1e6,
                top_kernel_sum_ms={k: round(v / 1e6, 3) for k, v in kernels.most_common(10)})


def counters(path):
    total = Counter()
    by_kernel = defaultdict(Counter)
    for item in rows(path):
        key = item["Counter_Name"]
        value = float(item["Counter_Value"])
        total[key] += value
        by_kernel[item["Kernel_Name"]][key] += value
    if not total:
        raise ValueError("No counter samples")
    zero = sorted(k for k, v in total.items() if v == 0)
    return dict(all_zero_check_support=zero, totals=total, kernels=by_kernel)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("directory", type=Path)
    p.add_argument("--timing", type=Path)
    args = p.parse_args()

    def one(suffix, optional=False):
        matches = list(args.directory.rglob("*_" + suffix + ".csv"))
        if optional and not matches:
            return None
        if len(matches) != 1:
            p.error(f"expected one {suffix} CSV, found {len(matches)}")
        return matches[0]
    if any(args.directory.rglob("*_counter_collection.csv")):
        if args.timing:
            p.error("--timing applies only to a timeline")
        result = counters(one("counter_collection"))
    else:
        duration = None
        host = []
        if args.timing:
            with args.timing.open() as f:
                for line in f:
                    if line.startswith("RDT "):
                        _, name, a, b = line.split()
                        host.append((int(a), int(b), name))
                f.seek(0)
                samples = [x["data"]["decode_ns"] for line in f if line.startswith("{")
                           and (x := json.loads(line)).get("event") == "summary"]
            if len(samples) != 1 or samples[0] <= 0:
                p.error("expected one nonempty decode summary")
            duration = samples[0]
        copies = one("memory_copy_trace", optional=True)
        result = timeline(one("kernel_trace"), copies, duration, host)
        result["copy_trace_present"] = copies is not None
        if copies is None:
            result["kernel_without_h2d_ms"] = None
            result["h2d_ms"] = result["h2d_with_kernel_ms"] = None
        result["estimated_decode_window"] = bool(duration)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
