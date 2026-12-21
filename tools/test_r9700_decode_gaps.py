"""Check multi-turn accounting with synthetic monotonic timestamps."""
from pathlib import Path
import tempfile
import unittest

from r9700_decode_gaps import csv_intervals, intervals, report


class DecodeGaps(unittest.TestCase):
    def setUp(self):
        self.ms = 1_000_000
        self.turns = [dict(chunks_ns=[i*self.ms], end_ns=(i+10)*self.ms) for i in (10, 30)]
        self.spans = [(a*self.ms, b*self.ms, kind, "") for a, b, kind in [
            (5, 14, "kernel"), (12, 16, "dma"), (13, 15, "dma"),
            (16, 17, "runtime"), (21, 28, "kernel"),
            (32, 34, "kernel"), (36, 45, "dma")]]

    def test_clip_and_weight_turns(self):
        waits = [(15*self.ms, 19*self.ms), (18*self.ms, 31*self.ms)]
        data = report(self.turns, self.spans, waits, 4)
        self.assertEqual(data["ms_per_token"], dict(
            window=5, kernel=1.5, dma=2, overlap=0.5, gap=1.75,
            dma_without_kernel=1.5, kernel_without_dma=1, runtime_only=0.25,
            gap_over_1ms=1.75, gap_in_ssd_wait=1, gap_outside_ssd_wait=0.75,
            gap_over_1ms_in_ssd_wait=1))
        self.assertNotIn("gap_in_ssd_wait", report(self.turns, self.spans, None, 4)["ms_per_token"])

    def test_reject_unaligned_input(self):
        for turns, spans, count in [([], self.spans, 4),
                                    ([dict(chunks_ns=[])], self.spans, 4),
                                    ([dict(chunks_ns=[1, 3, 2], end_ns=4)], self.spans, 4),
                                    (self.turns[::-1], self.spans, 4),
                                    (self.turns, self.spans[:4], 4),
                                    (self.turns, self.spans, 0)]:
            with self.assertRaises(ValueError):
                report(turns, spans, [], count)

    def test_clock_files(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "input"
            p.write_text("Start_Timestamp,End_Timestamp,Kernel_Name\n1,3,copyBuffer\n")
            self.assertEqual(list(csv_intervals(p, True)), [(1, 3, "runtime", "")])
            self.assertEqual(list(csv_intervals(p)), [(1, 3, "dma", "")])
            p.write_text("Start_Timestamp,End_Timestamp\n5,1\n")
            with self.assertRaises(ValueError):
                list(csv_intervals(p))
            p.write_text("2 6\n7 7\n")
            self.assertEqual(list(intervals(p)), [(2, 6)])
            p.write_text("6 2\n")
            with self.assertRaises(ValueError):
                list(intervals(p))
