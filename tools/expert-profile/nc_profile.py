"""Convert nc_collect_profile JSON to equal-domain routed expert scores.

Set NC_MODEL, NC_DOMAINS (JSON mapping public domain names to text), NC_COUNTS.
cargo test --release --features nc-hip-server --lib nc_collect_profile -- --ignored
python3 tools/expert-profile/nc_profile.py "$NC_COUNTS" >profile.json
Set HAYASE_NC_EXPERT_PROFILE to the resulting path at server startup.
"""

import argparse
import json
import sys


def normalize(rows):
    if not rows or any(len(r) != 512 for r in rows):
        raise ValueError("expected 512 experts per routed layer")
    n = sum(rows[0])
    if not n or n % 10 or any(sum(r) != n or min(r) < 0 for r in rows):
        raise ValueError("inconsistent route counts")
    return [[v / n for v in row] for row in rows]


def mean(data, names, part):
    rows = [normalize(data[f"{name}/{part}"]) for name in names]
    return [
        [round(sum(col) * 1e8 / len(rows)) for col in zip(*layer, strict=True)]
        for layer in zip(*rows, strict=True)
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("counts")
    parser.add_argument("--slots", type=int, default=0, help="main-model matrix slots")
    args = parser.parse_args()
    with open(args.counts) as f:
        data = json.load(f)
    names = sorted({key.rsplit("/", 1)[0] for key in data})
    train = mean(data, names, "train")
    hold = mean(data, names, "hold")
    if len(train) != len(hold) or not train:
        raise ValueError("inconsistent layer count")
    if args.slots:
        for cost in (0, 25, 50, 75, 100):
            order = sorted(
                (-score * weight, layer, side, i)
                for layer, row in enumerate(train)
                for i, score in enumerate(row)
                for side, weight in enumerate((100, cost))
            )
            hits = [0, 0]
            for _, layer, side, i in order[:args.slots]:
                hits[side] += hold[layer][i]
            print(cost, *(round(v / len(hold) / 1e6, 2) for v in hits), file=sys.stderr)
    json.dump(train, sys.stdout, separators=(",", ":"))
    print()


if __name__ == "__main__":
    main()
