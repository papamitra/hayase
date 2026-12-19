"""Create the synthetic inputs for NC's 32K prefill test.

Run python3 tools/nc_pp32.py DIR, then set NC_MODEL to the checkpoint
directory and NC_PP_TASKS to DIR/nc-pp32.json. On GB10 run
cargo test --release --no-default-features --features nc-server --lib \
    nc_prompt_speed -- --ignored --nocapture
"""
import argparse
import json
from pathlib import Path
import random

from benchmark_1214 import TASKS, records


def prepare_nc(directory):
    """Recreate trial zero's first 20 cases, restricting to 32K for NC."""
    names = [(n, j, k, kind) for n in (4096, 32768)
             for j, kind in enumerate(TASKS) for k in range(3)]
    random.Random(1214).shuffle(names)
    cases = [("".join(f"Item {i} costs {17*i+9} credits.\n" for i in range(90)),
              "Explain the pattern.")]
    for n, j, k, kind in names[:20]:
        if n == 32768:
            cases.append(("".join(records(kind, n + j * 100 + k, n // 22)), TASKS[kind][k]))
    assert len(cases) == 11
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "nc-pp32.json").write_text(json.dumps(cases))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    prepare_nc(parser.parse_args().directory)
