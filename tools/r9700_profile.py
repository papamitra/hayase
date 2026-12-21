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


def host_spans(lines):
    """Read only the CLOCK_MONOTONIC intervals from a diagnostic log."""
    for line in lines:
        if line.startswith("RDT "):
            _, name, start, end = line.split()
            a, b = int(start), int(end)
            if not 0 <= a <= b:
                raise ValueError(f"invalid host timestamps for {name}")
            if a < b:
                yield a, b, name


def eviction_overlap(samples, spans, start, end):
    # KFD increments evicted_ms on resume. Polling delay and ms rounding
    # shift the inferred intervals. Never subtract this estimate from TPS.
    intervals = []
    previous = None
    for t, value in samples:
        if previous:
            ts, old = previous
            if t <= ts or value < old:
                raise ValueError("expected monotonic samples from one KFD process")
            if value > old:
                a, b = max(start, t - (value - old) * 1_000_000), min(end, t)
                if a < b:
                    intervals.append((a, b))
        previous = (t, value)

    def merged(ranges):
        result = []
        for a, b in sorted(ranges):
            if result and a <= result[-1][1]:
                result[-1] = (result[-1][0], max(b, result[-1][1]))
            else:
                result.append((a, b))
        return result

    evicted = merged(intervals)
    kernels = merged((a, b) for a, b, kind, _ in spans if kind == "kernel")
    overlap = total = i = 0
    for a, b in evicted:
        total += b - a
        while i < len(kernels) and kernels[i][0] < b:
            x, y = kernels[i]
            overlap += max(0, min(y, b) - max(x, a))
            if y > b:
                break
            i += 1
    return dict(total_ms=total / 1e6, in_kernel_ms=overlap / 1e6,
                in_gap_ms=(total - overlap) / 1e6)


def timeline(kernels, copies, duration, host=(), kfd=None):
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
    report = summarize(spans, start, end, host)
    if not copies:
        report["gpu_gaps"] = None
    if kfd:
        with kfd.open() as f:
            samples = (tuple(map(int, line.split()[:2])) for line in f if line.strip())
            report["estimated_kfd_eviction"] = eviction_overlap(samples, spans, start, end)
    return report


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
    # Count contiguous gaps in the union of kernels, runtime and copies.
    # CPU edges may split a gap into pieces but must not reset its length.
    gpu_gaps = []
    stage_gaps = Counter()
    gap_ns = wait_ns = 0
    measured_wait = any(kind == "cpu:finish_expert_read" for _, kind, _ in events)
    prev = start
    for at, kind, delta in sorted(events) + [(end, "end", 0)]:
        busy = any(active.values())
        if not busy:
            gap_ns += at - prev
            if stages["finish_expert_read"]:
                wait_ns += at - prev
            # Different stages can overlap. Count nested instances of a single
            # stage only once, even when the host splits a long GPU gap.
            if at > prev:
                for name, count in stages.items():
                    if count:
                        stage_gaps[name] += at - prev
        if gap_ns and ((busy and at > prev) or at == end):
            gpu_gaps.append((gap_ns, wait_ns))
            gap_ns = wait_ns = 0
        if kind == "end":
            break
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
    def gap_summary(intervals):
        return dict(count=len(intervals), total_ms=sum(g for g, _ in intervals) / 1e6,
                    expert_wait_overlap_ms=(sum(w for _, w in intervals) / 1e6
                                            if measured_wait else None))

    untraced = gap_summary(gpu_gaps)
    if stage_gaps:
        untraced["host_overlap_ms"] = {k: v / 1e6 for k, v in stage_gaps.items()}
    untraced["over_1ms"] = gap_summary([(g, w) for g, w in gpu_gaps if g > 1_000_000])
    return dict(gpu_gaps=untraced, window_ms=(end - start) / 1e6, calls=calls, kernel_gaps=kernel_gaps,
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
    p.add_argument("--kfd", type=Path, help="one GPU/process, whitespace columns: CLOCK_MONOTONIC ns, cumulative evicted_ms")
    args = p.parse_args()

    def one(suffix, optional=False):
        matches = list(args.directory.rglob("*_" + suffix + ".csv"))
        if optional and not matches:
            return None
        if len(matches) != 1:
            p.error(f"expected one {suffix} CSV, found {len(matches)}")
        return matches[0]
    if any(args.directory.rglob("*_counter_collection.csv")):
        if args.timing or args.kfd:
            p.error("--timing/--kfd apply only to a timeline")
        result = counters(one("counter_collection"))
    else:
        duration = None
        host = []
        if args.timing:
            with args.timing.open() as f:
                host.extend(host_spans(f))
                f.seek(0)
                samples = [x["data"]["decode_ns"] for line in f if line.startswith("{")
                           and (x := json.loads(line)).get("event") == "summary"]
            if len(samples) != 1 or samples[0] <= 0:
                p.error("expected one nonempty decode summary")
            duration = samples[0]
        copies = one("memory_copy_trace", optional=True)
        result = timeline(one("kernel_trace"), copies, duration, host, args.kfd)
        result["copy_trace_present"] = copies is not None
        if copies is None:
            result["kernel_without_h2d_ms"] = None
            result["h2d_ms"] = result["h2d_with_kernel_ms"] = None
        result["estimated_decode_window"] = bool(duration)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
