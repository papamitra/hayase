"""Merge Hayase's per-label routing statistics and export from a portable master."""

import argparse
import csv
import json
import math
import struct
from fractions import Fraction
from pathlib import Path

L, E, K = 40, 384, 6


def validate(group):
    n = group["tokens"]
    if not isinstance(n, int) or n <= 0 or len(group["layers"]) != L:
        raise ValueError("invalid token count or layer count")
    for row in group["layers"]:
        if len(row) != E:
            raise ValueError("invalid expert count")
        totals = [0] * K
        for entry in row:
            ranks = entry["ranks"]
            if len(ranks) != K or any(type(x) is not int or x < 0 for x in ranks):
                raise ValueError("invalid rank histogram")
            if sum(ranks) > n or not 0 <= entry["share"] <= sum(ranks):
                raise ValueError("invalid hit count or weight")
            for i, count in enumerate(ranks):
                totals[i] += count
        if totals != [n] * K or not math.isclose(
            math.fsum(e["share"] for e in row), n, rel_tol=1e-9
        ):
            raise ValueError("expected one hit per rank and unit total share per token")


def pack(directory, model, quantization):
    manifest = json.loads((directory / "manifest.json").read_text())
    raw = json.loads((directory / "stats.json").read_text())
    labels = manifest["labels"]
    if (
        raw["version"] != 1
        or set(raw["groups"]) != set(labels)
        or set(labels) != set(manifest["group_tokens"])
        or len(set(labels.values())) != len(labels)
    ):
        raise ValueError("incompatible groups")
    groups = {}
    for key, group in raw["groups"].items():
        validate(group)
        if group["tokens"] != manifest["group_tokens"][key]:
            raise ValueError("incorrect group size")
        groups[labels[key]] = group
    if sum(g["tokens"] for g in groups.values()) != manifest["tokens"]:
        raise ValueError("token count mismatch")
    return {
        "version": 1,
        "model": model,
        "quantization": quantization,
        "num_layers": L,
        "num_experts": E,
        "top_k": K,
        "measure": "prefill",
        "recipe": manifest,
        "groups": groups,
    }


def merge(base, addition):
    """Join independently profiled, disjoint labels with no frequency rescaling."""
    for field in (
        "version",
        "model",
        "quantization",
        "measure",
        "num_layers",
        "num_experts",
        "top_k",
    ):
        if base[field] != addition[field]:
            raise ValueError("incompatible profiles: " + field)
    if base["groups"].keys() & addition["groups"].keys():
        raise ValueError("overlapping labels")
    groups = base["groups"] | addition["groups"]
    for group in groups.values():
        validate(group)
    recipes = [base["recipe"], addition["recipe"]]
    total = sum(g["tokens"] for g in groups.values())
    if any(
        sum(g["tokens"] for g in m["groups"].values()) != m["recipe"]["tokens"]
        for m in (base, addition)
    ):
        raise ValueError("component token count mismatch")
    return {
        **base,
        "groups": groups,
        "recipe": {"tokens": total, "components": recipes},
    }


def select(master, domain="all", side="both", *, by_share=False):
    if (
        master["version"],
        master["num_layers"],
        master["num_experts"],
        master["top_k"],
    ) != (1, L, E, K):
        raise ValueError("unsupported master")
    found = [
        group
        for name, group in master["groups"].items()
        if (domain == "all" or name.startswith(domain + "/"))
        and (side == "both" or name.endswith("/" + side))
    ]
    if not found:
        raise ValueError("no matching samples")
    n = sum(g["tokens"] for g in found)
    if by_share:
        for group in found:
            validate(group)
        # Sum the original normalized router weights across all selected tokens.
        # Keep STRP order-only so the score cannot be mistaken for a hit count.
        return n, [
            [math.fsum(g["layers"][l][e]["share"] for g in found) for e in range(E)]
            for l in range(L)
        ]
    counts = [
        [sum(sum(g["layers"][l][e]["ranks"]) for g in found) for e in range(E)]
        for l in range(L)
    ]
    return n, counts


def cold_map(master, percent, groups=()):
    """Use a strict per-token selection rate, averaging named groups equally."""
    if not 0 < percent <= 100:
        raise ValueError("expected a percentage in (0, 100]")
    for group in master["groups"].values():
        validate(group)
    parts = []
    used = set()
    for group in groups:
        subset = {}
        for prefix in group.split(","):
            matches = {
                k: v for k, v in master["groups"].items() if k.startswith(prefix + "/")
            }
            if not matches or used.intersection(matches):
                raise ValueError(f"missing or overlapping domain: {prefix}")
            used.update(matches)
            subset.update(matches)
        parts.append(select({**master, "groups": subset}))
    if not parts:
        parts.append(select(master))
    # Integer comparisons keep experts exactly on the threshold.
    common = math.lcm(*(n for n, _ in parts))
    cutoff = Fraction(str(percent)) * common * len(parts) / 100
    weights = [(common // n, rows) for n, rows in parts]
    return [
        [
            e
            for e in range(E)
            if sum(w * rows[layer][e] for w, rows in weights) < cutoff
        ]
        for layer in range(L)
    ]


def strp(counts):
    # Same tie handling as tools/ds41/make_profile.py: interleave unseen IDs.
    pairs = [(l, e) for l in range(L) for e in range(E)]
    seen = sorted(
        (p for p in pairs if counts[p[0]][p[1]]), key=lambda p: -counts[p[0]][p[1]]
    )
    missing = [[e for e, c in enumerate(row) if not c] for row in counts]
    order = seen + [
        (l, row[i])
        for i in range(max(map(len, missing)))
        for l, row in enumerate(missing)
        if i < len(row)
    ]
    inverse = {p: i for i, p in enumerate(order)}
    return (
        struct.pack("<4s5I", b"STRP", 1, L, E, L * E, L * E)
        + b"".join(struct.pack("<HH", *p) for p in order)
        + struct.pack(f"<{L * E}I", *(inverse[p] for p in pairs))
    )


def iq1s_steps(shares):
    """Order reductions by estimated loss per saved byte for 1214 UD-IQ1_S."""
    # Per-layer GGUF bytes per 256 weights (gate/up use the same type).
    iq1, mixed, iq2 = (50, 50), (50, 66), (66, 66)
    shapes = [iq1] * 20 + [mixed] * 10 + [iq2] * 5 + [mixed] * 4 + [iq2]
    # The loss of retaining p of the largest groups is approximated by
    # 1 - p**0.8. For these layouts only 1, 2 and 8 eighths lie on the
    # efficient frontier. The mixed layout goes directly from 8 to 1.
    steps = []
    for layer, (gate, down) in enumerate(shapes):
        raw = (2 * gate + down) * 46080
        group_bytes = 2 if down == 50 else 3

        def compact(k):
            return 512 + 2 * gate * k * 5760 + (2 + 4 * k * group_bytes) * 46080

        levels = (1,) if gate != down else (2, 1)
        previous, prev_size = 8, raw
        for k in levels:
            size = compact(k)
            cost = ((previous / 8) ** 0.8 - (k / 8) ** 0.8) / (prev_size - size)
            for expert, share in enumerate(shares[layer]):
                steps.append((share * cost, layer * E + expert, -k))
            previous, prev_size = k, size

    # A sequence of little-endian u16s. High bit means retain two
    # eighths, clear means one. The low 15 bits identify the expert.
    return b"".join(struct.pack("<H", i | ((-neg_k - 1) << 15))
                    for _, i, neg_k in sorted(steps))


def export(master, path, fmt, domain, side):
    n, counts = select(master, domain, side, by_share=fmt in ("strp-share", "iq1s-steps"))
    if fmt == "iq1s-steps":
        path.write_bytes(iq1s_steps(counts))
    elif fmt in ("strp", "strp-share"):
        path.write_bytes(strp(counts))
    elif fmt == "cold64":
        cold = [sorted(range(E), key=lambda e: (row[e], -e))[:64] for row in counts]
        path.write_text(json.dumps(cold) + "\n")
    elif fmt == "counts":
        with path.open("w") as f:
            for layer, row in enumerate(counts):
                print(layer, *row, file=f)
    elif fmt == "csv":
        with path.open("w", newline="") as f:
            out = csv.writer(f)
            out.writerow(["layer", "expert", "hits", "tokens", "frequency_pct"])
            for l, row in enumerate(counts):
                for e, c in enumerate(row):
                    out.writerow([l, e, c, n, 100 * c / n])
    print(
        domain,
        side,
        n,
        "tokens,",
        sum(c > 0 for row in counts for c in row),
        "observed pairs",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("pack")
    build.add_argument("directory", type=Path)
    build.add_argument("--model", required=True)
    build.add_argument("--quantization", required=True)
    join = sub.add_parser("merge")
    join.add_argument("base", type=Path)
    join.add_argument("addition", type=Path)
    join.add_argument("output", type=Path)
    cold = sub.add_parser("cold-map", help="export a variable-size DSpark cold map")
    cold.add_argument("master", type=Path)
    cold.add_argument("output", type=Path)
    cold.add_argument("--below-pct", type=Fraction, default=Fraction(1, 4))
    cold.add_argument(
        "--group",
        action="append",
        default=[],
        help="comma-separated domain prefixes, repeat for equal weights",
    )
    out = sub.add_parser("export")
    out.add_argument("master", type=Path)
    out.add_argument("format", choices=["strp", "strp-share", "iq1s-steps", "counts", "cold64", "csv"])
    out.add_argument("output", type=Path)
    out.add_argument("--domain", default="all")
    out.add_argument("--side", default="both", choices=["both", "prompt", "answer"])
    args = parser.parse_args()
    if args.command == "cold-map":
        rows = cold_map(json.loads(args.master.read_text()), args.below_pct, args.group)
        args.output.write_text(json.dumps(rows) + "\n")
        print(sum(map(len, rows)), "cold experts")
    elif args.command == "merge":
        data = merge(
            json.loads(args.base.read_text()), json.loads(args.addition.read_text())
        )
        with args.output.open("x") as f:
            json.dump(data, f, separators=(",", ":"))
            f.write("\n")
    elif args.command == "pack":
        data = pack(args.directory, args.model, args.quantization)
        (args.directory / "master.json").write_text(
            json.dumps(data, separators=(",", ":")) + "\n"
        )
    else:
        export(
            json.loads(args.master.read_text()),
            args.output,
            args.format,
            args.domain,
            args.side,
        )
