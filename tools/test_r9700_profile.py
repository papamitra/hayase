"""Check interval accounting without a GPU."""
import tempfile
import unittest
from pathlib import Path

from r9700_profile import counters, summarize, eviction_overlap


class TraceTest(unittest.TestCase):
    def test_gpu_gaps_cover_only_untraced_intervals(self):
        ms = 1_000_000
        spans = [(0, ms, "kernel", ""), (ms, 2*ms, "runtime", ""),
                 (4*ms, 6*ms, "h2d", ""), (5*ms, 7*ms, "other_copy", "")]
        host = [(ms, 3*ms, "finish_expert_read"), (2*ms, 5*ms, "finish_expert_read")]
        gaps = summarize(spans, 0, 8*ms, host)["gpu_gaps"]
        self.assertEqual(gaps["count"], 2)
        self.assertEqual(gaps["total_ms"], 3)
        self.assertEqual(gaps["over_1ms"], dict(count=1, total_ms=2, expert_wait_overlap_ms=2))
        self.assertIsNone(summarize(spans, 0, 8*ms)["gpu_gaps"]["expert_wait_overlap_ms"])

    def test_eviction_during_kernel_and_gap(self):
        ms = 1_000_000
        spans = [(0, 5*ms, "kernel", ""), (2*ms, 7*ms, "kernel", ""),
                 (7*ms, 10*ms, "runtime", "")]
        samples = [(0, 10), (3*ms, 13), (8*ms, 17), (10*ms, 20)]
        self.assertEqual(eviction_overlap(samples, spans, ms, 9*ms),
                         dict(total_ms=7, in_kernel_ms=5, in_gap_ms=2))
        with self.assertRaises(ValueError):
            eviction_overlap([(0, 2), (ms, 1)], spans, 0, ms)

    def test_clip_and_merge_overlapping_streams(self):
        data = summarize([
            (0, 20, "h2d", ""), (10, 40, "h2d", ""),
            (12, 22, "kernel", "a"), (18, 25, "kernel", "b"),
            (45, 80, "other_copy", ""),
        ], 5, 50)
        self.assertEqual(data["h2d_ms"], 35 / 1e6)
        self.assertEqual(data["h2d_with_kernel_ms"], 13 / 1e6)
        self.assertEqual(data["calls"]["kernel"], 2)

    def test_kernel_gaps_include_dma_and_exclude_concurrent_kernels(self):
        spans = [(1, 9, "h2d", ""), (2, 4, "kernel", "x"), (3, 6, "kernel", "y"),
                 (6, 7, "kernel", "z"), (9, 11, "runtime", "copy")]
        gaps = summarize(spans, 0, 12)["kernel_gaps"]
        self.assertEqual(gaps["count"], 2)
        self.assertEqual(gaps["total_ms"], 7e-6)
        self.assertEqual(gaps["max_ms"], 5e-6)
        self.assertEqual(summarize([], 0, 12)["kernel_gaps"]["total_ms"], 12e-6)

    def test_gaps(self):
        data = summarize([(2, 6, "h2d", ""), (5, 7, "h2d", ""),
                          (7, 8, "h2d", ""), (1, 9, "kernel", "a")], 0, 12)
        gaps = data["h2d_gaps"]
        self.assertEqual(gaps["count"], 2)
        self.assertEqual(gaps["total_ms"], 6 / 1e6)
        self.assertEqual(gaps["kernel_ms"], 2 / 1e6)
        self.assertEqual(gaps["no_traced_work_ms"], 4 / 1e6)
        self.assertEqual(gaps["p95_us"], 4 / 1e3)
        self.assertIsNone(summarize([], 0, 12)["h2d_gaps"])

    def test_host_spans_leave_gpu_totals_unchanged(self):
        spans = [(0, 10, "kernel", "x"), (4, 6, "h2d", "")]
        data = summarize(spans, 0, 10, [(1, 8, "route"), (3, 7, "read")])
        self.assertEqual(data["kernel_without_h2d_ms"],
                         {"outside": 3e-6, "route": 3e-6, "read+route": 2e-6})
        self.assertEqual(data["h2d_gaps"], summarize(spans, 0, 10)["h2d_gaps"])

    def test_overlap_bound_respects_route_boundaries(self):
        # Equal busy times, but only two units of copy per six units of
        # computation before the first route decision.
        data = summarize([(0, 6, "kernel", "k"), (4, 10, "h2d", "")],
                         0, 10, [(1, 6, "route_batch")])
        self.assertEqual(data["h2d_gaps"]["fixed_phase_kernel_only_floor_ms"], 4e-6)

    def test_zero_counter_warning(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "pmc.csv"
            path.write_text("Kernel_Name,Counter_Name,Counter_Value\n"
                            "foo,read,0\nfoo,waves,4\nfoo,waves,8\n")
            data = counters(path)
        self.assertEqual(data["kernels"]["foo"]["waves"], 12)
        self.assertEqual(data["all_zero_check_support"], ["read"])


if __name__ == "__main__":
    unittest.main()
