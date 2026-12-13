#!/usr/bin/env python3
"""Fetch verified reference cuts or summarize Hayase --teacher-dir output (Python 3.11+)."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen

# https://huggingface.co/datasets/brandonmusic/DeepSeek-V4.1-Flash-1017-Teacher-Logits
# See README for upstream datasets and licenses. Hashes from cuts-2048.json.
BASE = (
    "https://huggingface.co/datasets/brandonmusic/DeepSeek-V4.1-Flash-1017-Teacher-Logits"
    "/resolve/68379d81e1d7c4fd7569b8499adc3ff7c7179362/cuts-2048"
)
HASHES = {
    0: "07f4d8ae488c3ae93548e63b4f82d6926f0864523e13a84fe6760c05442ff21c",
    76: "ba1ccf1246d46e0f20dd9da6d2538718b30378749be9f5ddc96bc38f264759a0",
    248: "0f6a11ff55b6977a74dadf31205cfeee523e264c74a24b588306e731b7af2c54",
    296: "7f22d88aa8306d4e8fa410c5fe653b4f17ca871d232e73bc29f7bba59f4cfcd5",
}


def verify(path, digest):
    with path.open("rb") as src:
        if hashlib.file_digest(src, "sha256").hexdigest() != digest:
            raise ValueError(f"SHA-256 mismatch for {path}")


def fetch(directory):
    directory.mkdir(parents=True, exist_ok=True)
    for cut, digest in HASHES.items():
        path = directory / f"eval2k-{cut:03}.safetensors"
        if path.exists():
            verify(path, digest)
        else:
            with tempfile.TemporaryDirectory(dir=directory) as tmp:
                part = Path(tmp) / path.name
                with urlopen(f"{BASE}/{path.name}", timeout=90) as src, part.open("wb") as dst:
                    shutil.copyfileobj(src, dst, 1024 * 1024)
                verify(part, digest)
                part.replace(path)
        print(f"Verified {path}", flush=True)


def summarize(scores, timing):
    with scores.open() as stream:
        cuts = [json.loads(line) for line in stream]
    with timing.open() as stream:
        records = []
        for line in stream:
            if not line.startswith("{"):
                continue
            event = json.loads(line)
            if event.get("event") == "summary":
                records.append(event)
    if [c["cut"] for c in cuts] != list(HASHES) or any(c["positions"] != 128 for c in cuts):
        raise ValueError("incomplete or unordered teacher results")
    if [r["request"] for r in records] != [1, 2, 3, 4]:
        raise ValueError("expected four timing summaries from a single run")
    rows = [r["data"] for r in records]
    if any(r["prompt_tokens"] != 1920 or r["generated_tokens"] < 2 for r in rows):
        raise ValueError("invalid prompt or too few generated tokens")
    positions = sum(c["positions"] for c in cuts)
    kl = sum(c["kl_sum"] for c in cuts) / positions
    if not math.isfinite(kl) or kl < -1e-10:
        raise ValueError("invalid KL")
    decoded = sum(r["generated_tokens"] - 1 for r in rows)
    return {
        "prefill_tok_s": sum(r["prompt_tokens"] for r in rows) * 1e9 / sum(r["prefill_ns"] for r in rows),
        "decode_tok_s": decoded * 1e9 / sum(r["decode_ns"] for r in rows),
        "decode_tokens": decoded,
        "kl_nats": kl,
        "positions": positions,
        "top1_matches": sum(c["hits"] for c in cuts),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--fetch", type=Path, metavar="DIR")
    group.add_argument("--summarize", nargs=2, type=Path, metavar=("SCORES", "TIMING"))
    args = parser.parse_args()
    if args.fetch:
        fetch(args.fetch)
    else:
        print(json.dumps(summarize(*args.summarize), indent=2))
