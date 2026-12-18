"""Compare two STRP permutations and report predicted coverage on a labeled corpus."""

import argparse
import json
import struct
from pathlib import Path

from convert import E, L, select


def ranking(path):
    data = path.read_bytes()
    if len(data) != 24 + L * E * 8 or struct.unpack_from("<4s5I", data) != (
        b"STRP",
        1,
        L,
        E,
        L * E,
        L * E,
    ):
        raise ValueError("expected DS4.1 STRP v1")
    pairs = list(struct.iter_unpack("<HH", data[24 : 24 + 4 * L * E]))
    inverse = struct.unpack_from(f"<{L * E}I", data, 24 + 4 * L * E)
    for i, (layer, expert) in enumerate(pairs):
        if layer >= L or expert >= E or inverse[layer * E + expert] != i:
            raise ValueError("invalid STRP permutation")
    return pairs


def compare(master, left, right, cutoffs, domain, side):
    _, counts = select(master, domain, side)
    total = sum(map(sum, counts))
    for k in cutoffs:
        if not 1 <= k <= L * E:
            raise ValueError("invalid number of slots")
        a, b = set(left[:k]), set(right[:k])

        def coverage(pairs):
            return round(100 * sum(counts[l][e] for l, e in pairs) / total, 3)

        yield {
            "domain": domain,
            "side": side,
            "slots": k,
            "common": len(a & b),
            "left_pct": coverage(a),
            "right_pct": coverage(b),
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("master", type=Path)
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path)
    parser.add_argument("--slots", nargs="+", type=int, required=True)
    parser.add_argument("--domain", default="all")
    parser.add_argument("--side", default="both", choices=["both", "prompt", "answer"])
    args = parser.parse_args()
    for result in compare(
        json.loads(args.master.read_text()),
        ranking(args.left),
        ranking(args.right),
        args.slots,
        args.domain,
        args.side,
    ):
        print(json.dumps(result))
