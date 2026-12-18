"""Run the R9700 reference recipe once, then validate and export aggregates."""

import argparse
import json
import os
import subprocess
from pathlib import Path

from convert import export, pack
from download import ROOT, digest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--hayase", type=Path, required=True)
    parser.add_argument(
        "--model", type=Path, required=True, help="1214 UD-IQ2_XXS first GGUF shard"
    )
    parser.add_argument("--timeout", type=int, default=1800)
    args = parser.parse_args()
    directory = args.directory.resolve()
    batch = directory / "batch.jsonl"
    manifest = json.loads((directory / "manifest.json").read_text())
    if digest(batch) != manifest["sha256"] or manifest["window"] > 16384:
        parser.error("input checksum mismatch or window exceeds 16384")
    stats = directory / "stats.json"
    if any(
        (directory / name).exists()
        for name in ("stats.json", "master.json", "mixed.bin")
    ):
        parser.error("use a new directory or convert existing statistics")
    cmd = [
        args.hayase.resolve(),
        "--config",
        ROOT.parents[1] / "configs" / "r9700-quality.toml",
        "--model",
        args.model.resolve(),
        "--expert-profile",
        "builtin:strata-ds",
        "--context",
        "16384",
        "--max-tokens",
        "1",
        "--prefill-chunk",
        "16384",
        "--wmma-experts",
        "--wmma-dense",
        "--vram-cache-mib",
        "22080",
        "--expert-stats-out",
        stats,
    ]
    with batch.open("rb") as src:
        subprocess.run(
            cmd,
            stdin=src,
            stdout=subprocess.DEVNULL,
            check=True,
            timeout=args.timeout,
            env=dict(os.environ, HSA_ENABLE_MWAITX="0"),
        )
    master = pack(directory, "DeepSeek-V4.1-Flash-1214", "UD-IQ2_XXS")
    (directory / "master.json").write_text(
        json.dumps(master, separators=(",", ":")) + "\n"
    )
    export(master, directory / "mixed.bin", "strp", "all", "both")


if __name__ == "__main__":
    main()
