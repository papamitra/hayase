"""Download the public inputs. Never execute code from a dataset."""

import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / ".local"
SOURCES = json.loads((ROOT / "sources.json").read_text())
GENERAL = json.loads((ROOT / "general.json").read_text())
STRATA = json.loads((ROOT / "strata.json").read_text())


def digest(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def inputs(group, download=False):
    repo, rev, _, files = (STRATA | GENERAL | SOURCES)[group]
    prefix = "" if group == "tokenizer" else "datasets/"
    for name, sha in files.items():
        path = DATA / group / Path(name).name
        if download and not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".part")
            url = f"https://huggingface.co/{prefix}{repo}/resolve/{rev}/{name}"
            if repo.startswith("https://raw.githubusercontent.com/"):
                url = f"{repo}/{rev}/{name}"
            subprocess.run(
                ["curl", "-fsSL", "--retry", "3", "-C", "-", "-o", tmp, url], check=True
            )
            if digest(tmp) != sha:
                raise ValueError(f"bad SHA256: {tmp}")
            tmp.replace(path)
        elif digest(path) != sha:
            raise ValueError(f"bad SHA256: {path}")
        yield path


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    corpus = parser.add_mutually_exclusive_group()
    corpus.add_argument("--strata", action="store_true")
    corpus.add_argument("--general", action="store_true")
    args = parser.parse_args()
    groups = STRATA if args.strata else GENERAL if args.general else SOURCES
    for group in {"tokenizer": SOURCES["tokenizer"], **groups}:
        for file in inputs(group, True):
            print(group, file.stat().st_size, "verified", flush=True)
