"""Download the public inputs. Never execute code from a dataset."""

import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / ".local"
SOURCES = json.loads((ROOT / "sources.json").read_text())


def digest(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


STRATA = json.loads((ROOT / "strata.json").read_text())


def inputs(group, download=False):
    repo, rev, _, files = (STRATA if group in STRATA else SOURCES)[group]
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
    parser.add_argument("--strata", action="store_true")
    args = parser.parse_args()
    for group in (
        {"tokenizer": SOURCES["tokenizer"], **STRATA} if args.strata else SOURCES
    ):
        for file in inputs(group, True):
            print(group, file.stat().st_size, "verified", flush=True)
