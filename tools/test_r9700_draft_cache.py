"""Synthetic tests for DSpark usage, actual misses and allocation replay."""
from collections import OrderedDict
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest

from r9700_draft_cache import instrument, miss_curve, read_trace, report


def trace():
    yield "unrelated diagnostic"
    for layer in range(3):
        yield f"DRAFT route {layer} [1, 1, 3]"
        yield f"DRAFT hit {layer} 3 1 4096"
        yield f"DRAFT hit {layer} 1 0 4096"


class DraftCache(unittest.TestCase):
    def test_claims_are_not_router_frequencies(self):
        result = report(trace(), 46, [1, 0, 0])
        self.assertEqual([s["slots"] for s in result["plan"]], [16, 15, 15])
        first = result["stages"][0]
        self.assertEqual(first["frequency"][:4], [0, 2, 0, 1])
        self.assertEqual(first["claims"], 2)
        self.assertEqual(first["miss_bytes"], 4096)
        self.assertEqual(result["plan"][0]["pinned_experts"], [3])
        self.assertEqual(first["estimated_misses"], 1)
        self.assertEqual(result["stages"][1]["estimated_misses"], 2)

    def test_replay_does_not_fit_the_test_trace(self):
        plan = [dict(slots=n, pinned_experts=[1, 3]) for n in (54, 33, 25)]
        result = report(trace(), plan=plan)
        self.assertEqual(result["plan"], plan)
        self.assertEqual([s["estimated_misses"] for s in result["stages"]], [0, 0, 0])

    def test_stack_distance_matches_lru(self):
        seq = random.Random(27).choices(range(128), k=2000)
        for pins in ([], [0, 17, 23]):
            for size, predicted in miss_curve(seq, pins).items():
                cache = OrderedDict()
                actual = 0
                for i in seq:
                    if i in pins:
                        continue
                    if i in cache:
                        cache.move_to_end(i)
                    else:
                        actual += 1
                        if len(cache) == size - len(pins):
                            cache.popitem(last=False)
                        cache[i] = True
                self.assertEqual(predicted, actual)

    def test_rejects_bad_or_incomplete_records(self):
        lines = list(trace())
        for broken in ([], lines[:-1], lines[:-3], lines[1:3] + lines[2:],
                       lines[:2] + ["DRAFT hit 0 128 0 4096"] + lines[3:],
                       lines[:-1] + ["DRAFT hit 2 1 1 1024"]):
            with self.assertRaises(ValueError):
                read_trace(broken)
        with self.assertRaises(ValueError):
            report(trace(), 45, [1, 0, 0])
        with self.assertRaises(ValueError):
            report(trace(), plan=[dict(slots=32, pinned_experts=[2, 2])] * 3)

    def test_instrumentation_is_isolated(self):
        with self.assertRaises(ValueError):
            instrument(Path("src/draft"))
        with TemporaryDirectory() as tmp:
            dst = Path(tmp) / "src"
            instrument(dst)
            self.assertIn("DRAFT hit ", (dst / "packed_gpu.rs").read_text())
            self.assertIn("DRAFT route ", (dst / "models/deepseek41/dspark.rs").read_text())
            with self.assertRaises(FileExistsError):
                instrument(dst)


if __name__ == "__main__":
    unittest.main()
