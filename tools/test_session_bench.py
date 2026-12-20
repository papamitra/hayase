"""Check SSE timing without starting an inference server."""
import io
import json
import unittest
from unittest.mock import patch

import session_bench


class TimingTest(unittest.TestCase):
    def test_one_timestamp_per_nonempty_event(self):
        def data(**fields):
            return b"data: " + json.dumps(fields).encode() + b"\n"

        stream = io.BytesIO(
            data(choices=[{"delta": {"role": "assistant"}}])
            + data(choices=[{"delta": {"reasoning_content": "a", "content": "b"}}])
            + data(choices=[{"delta": {"content": "c"}}])
            + data(usage={"prompt_tokens": 4, "completion_tokens": 3,
                          "prompt_tokens_details": {"cached_tokens": 1}})
            + b"data: [DONE]\n"
        )
        timeline = io.StringIO()
        with patch("session_bench.urllib.request.urlopen", return_value=stream), \
             patch("session_bench.time.monotonic_ns", side_effect=[10, 20, 40, 50]):
            result = session_bench.request("http://localhost", "test", [], 0, timeline)
        self.assertEqual(json.loads(timeline.getvalue()), {
            "turn": 1, "start_ns": 10, "chunks_ns": [20, 40], "end_ns": 50,
        })
        self.assertEqual((result["first_ns"], result["decode_ns"]), (10, 30))
