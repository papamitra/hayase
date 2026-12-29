"""Run one prefill calibration, then validate and export aggregates."""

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
        "--model", type=Path, required=True, help="First 1214 GGUF shard for the selected recipe"
    )
    parser.add_argument(
        "--recipe",
        choices=("r9700-iq2-xxs", "gb10-iq1-s"),
        default="r9700-iq2-xxs",
        help="Match the GPU and GGUF quantization used for collection.",
    )
    parser.add_argument("--timeout", type=int)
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
    gb10 = args.recipe == "gb10-iq1-s"
    if gb10:
        options = [
            "--vram-cache-mib", "98500", "--warm-expert-cache", "--io-uring",
            "--k-tensor-prefill", "--resident-experts-first", "--batch-resident-experts",
            "--fuse-expert-gate-up",
        ]
    else:
        options = ["--wmma-experts", "--wmma-dense", "--vram-cache-mib", "22080"]
    cmd = [
        args.hayase.resolve(),
        "--config",
        ROOT.parents[1] / "configs" / ("gb10-quality.toml" if gb10 else "r9700-quality.toml"),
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
        *options,
        "--expert-stats-out",
        stats,
    ]
    with batch.open("rb") as src:
        subprocess.run(
            cmd,
            stdin=src,
            stdout=subprocess.DEVNULL,
            check=True,
            timeout=args.timeout if args.timeout is not None else (2100 if gb10 else 1800),
            env=None if gb10 else dict(os.environ, HSA_ENABLE_MWAITX="0"),
        )
    master = pack(directory, "DeepSeek-V4.1-Flash-1214", "UD-IQ1_S" if gb10 else "UD-IQ2_XXS")
    (directory / "master.json").write_text(
        json.dumps(master, separators=(",", ":")) + "\n"
    )
    export(master, directory / "mixed.bin", "strp-share" if gb10 else "strp", "all", "both")


if __name__ == "__main__":
    main()
