"""Measure three DSpark layers on synthetic inputs, outside the production build.

From the repository root, prepare a disposable build directory with a copy of
the manifest, lockfile, build script, configs/ and gpu/ but no src/. Run

    python3 tools/r9700_draft_cache.py instrument /tmp/draft/src

Build and run as usual with DSpark. Filter stderr for lines beginning with
'DRAFT ' from one process. Keep the normal replaceable cache enabled. Then run

    python3 tools/r9700_draft_cache.py report train.log --slots 112 > train.json
    python3 tools/r9700_draft_cache.py report test.log --plan train.json

The estimate replays observed claims in order, starting cold except for pins.
It excludes initial loads. Reordering, changed routing or non-LRU eviction can
affect actual misses. Don't time a tracing build or use it on private prompts.
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import shutil

LAYERS = 3
EXPERTS = 128
# Leave room for every routed expert in a five-row, top-three proposal.
WINDOW = 15


def instrument(dst):
    src = Path("src").resolve()
    if dst.resolve().is_relative_to(src):
        raise ValueError("destination inside source")
    shutil.copytree(src, dst)

    def insert(module, marker, code, *, after=False):
        path = dst / (module + ".rs")
        data = path.read_text()
        if data.count(marker) != 1:
            raise ValueError(f"unexpected implementation in {module}")
        replacement = marker + "\n" + code if after else code + "\n" + marker
        path.write_text(data.replace(marker, replacement))

    insert("packed_gpu/routed", "    pub(super) fn capacity(&self) -> usize {", """
    pub(super) fn is_draft_cache(&self) -> bool {
        self.layers.len() == 3 && self.layers.iter().all(|l| l.layout.experts == 128)
    }""")
    insert("packed_gpu", "    fn record_expert_claim(&mut self, claim: Claim) {", """\
        if self.routed.as_ref().is_some_and(|c| c.is_draft_cache()) {
            let (stage, id) = claim.route();
            let bytes = claim.sizes.iter().sum::<usize>();
            eprintln!("DRAFT hit {stage} {id} {} {bytes}", u8::from(claim.hit));
        }""", after=True)
    insert("models/deepseek41/dspark",
           "        let (mut uses, experts) = expert_plan(&parameters.experts, entries);", """\
        let ids = entries.iter().filter(|(id, _)| *id != 0)
            .map(|(id, _)| id - 1).collect::<Vec<_>>();
        eprintln!("DRAFT route {stage} {ids:?}");""")


def read_trace(lines):
    raw = [Counter() for _ in range(LAYERS)]
    claims = [[] for _ in raw]
    misses = [0] * LAYERS
    pending = set()
    payload = None
    windows = 0
    for number, line in enumerate(lines, 1):
        if not line.startswith("DRAFT "):
            continue
        try:
            _, event, stage, data = line.split(maxsplit=3)
            layer = int(stage)
            if not 0 <= layer < LAYERS:
                raise ValueError
            if event == "route":
                ids = json.loads(data)
                if pending or layer != windows % LAYERS or not isinstance(ids, list):
                    raise ValueError
                if len(ids) > WINDOW or any(type(i) is not int or not 0 <= i < EXPERTS for i in ids):
                    raise ValueError
                raw[layer].update(ids)
                pending = set(ids)
                windows += 1
            elif event == "hit":
                expert, hit, size = map(int, data.split())
                if layer != (windows - 1) % LAYERS or hit not in (0, 1) or size <= 0:
                    raise ValueError
                if payload is not None and size != payload:
                    raise ValueError
                payload = size
                pending.remove(expert)
                claims[layer].append(expert)
                misses[layer] += 1 - hit
            else:
                raise ValueError
        except (ValueError, KeyError):
            raise ValueError(f"invalid draft trace at line {number}") from None
    if pending or not payload or windows % LAYERS:
        raise ValueError("empty or truncated draft trace")
    return raw, claims, misses, payload


def miss_curve(sequence, pins):
    """Count LRU misses at each total capacity, without replaying every size."""
    distances = Counter()
    stack = []
    for expert in sequence:
        if expert in pins:
            continue
        if expert in stack:
            depth = stack.index(expert)
            stack.pop(depth)
        else:
            depth = EXPERTS
        distances[depth] += 1
        stack.insert(0, expert)
    misses = sum(distances.values())
    curve = {}
    for slots in range(len(pins) + 1, EXPERTS + 1):
        misses -= distances[slots - len(pins) - 1]
        if slots >= len(pins) + WINDOW:
            curve[slots] = misses
    return curve


def recommend(claims, slots, keep):
    pins = [[i for i, _ in Counter(seq).most_common(k)] for seq, k in zip(claims, keep)]
    curves = [miss_curve(seq, fixed) for seq, fixed in zip(claims, pins)]
    candidates = ((a, b, slots - a - b) for a in curves[0] for b in curves[1]
                  if slots - a - b in curves[2])
    sizes = min(candidates, key=lambda s: (sum(c[n] for c, n in zip(curves, s)),
                                           sum(n * n for n in s)), default=None)
    if sizes is None:
        raise ValueError("budget cannot fit three layers with 15 replaceable slots each")
    return [dict(slots=n, pinned_experts=p) for n, p in zip(sizes, pins)]


def report(lines, slots=112, keep=(0, 0, 0), plan=None):
    raw, claims, misses, payload = read_trace(lines)
    if plan is None:
        if len(keep) != LAYERS or not all(0 <= n <= EXPERTS - WINDOW for n in keep):
            raise ValueError("expected three valid pin counts")
        plan = recommend(claims, slots, keep)
    if not isinstance(plan, list) or len(plan) != LAYERS:
        raise ValueError("expected a three-layer plan")
    stages = []
    for counts, seq, observed, choice in zip(raw, claims, misses, plan):
        n, pins = choice["slots"], choice["pinned_experts"]
        if (type(n) is not int or not isinstance(pins, list)
                or any(type(i) is not int or not 0 <= i < EXPERTS for i in pins)
                or len(set(pins)) != len(pins) or not WINDOW + len(pins) <= n <= EXPERTS):
            raise ValueError("invalid slots or pinned experts")
        stages.append(dict(uses=sum(counts.values()), distinct=len(counts),
                           frequency=[counts[i] for i in range(EXPERTS)],
                           claims=len(seq), misses=observed, miss_bytes=observed * payload,
                           estimated_misses=miss_curve(seq, pins)[n]))
    return dict(stages=stages, plan=plan, expert_bytes=payload)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("instrument").add_argument("dst", type=Path)
    summary = commands.add_parser("report")
    summary.add_argument("log", type=Path)
    summary.add_argument("--slots", type=int, help="total draft slots, default 112")
    summary.add_argument("--pin", type=int, nargs=3, help="keep frequent experts per layer")
    summary.add_argument("--plan", type=Path, help="replay a previous report's layout")
    args = parser.parse_args()
    if args.command == "instrument":
        instrument(args.dst)
    else:
        if args.plan and (args.slots is not None or args.pin is not None):
            parser.error("--plan already defines slots and pinned experts")
        try:
            plan = json.loads(args.plan.read_text())["plan"] if args.plan else None
            with args.log.open() as log:
                result = report(log, 112 if args.slots is None else args.slots, args.pin or (0, 0, 0), plan)
            print(json.dumps(result))
        except (KeyError, TypeError, ValueError, OSError) as exc:
            parser.error(str(exc))
