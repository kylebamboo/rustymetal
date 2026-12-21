#!/usr/bin/env python3
"""Unit tests for `scripts/bench_matrix.py` (stdlib unittest; no GPU, no model files): the
rustmlx result-file key mapping of `--kv-dtype` and the `/usr/bin/time -l` footer stripping in
failure reports. Run: `python3 scripts/test_bench_matrix.py`."""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_matrix as bm

FOOTER = (
    "        0.00 real         0.00 user         0.00 sys\n"
    "             1392640  maximum resident set size\n"
    "                   0  average shared memory size\n"
    "             9496242  instructions retired\n"
    "             5934543  cycles elapsed\n"
    "             1491160  peak memory footprint\n"
)
ERR = (
    "Error: unknown error: KV store dtype F16 under BF16 activations: a F16 store needs f32 "
    "activations (the embedding's dtype; f32 for a quantised GGUF embedding) or F16 ones; "
    "this model's cache stores BF16\n"
)


class KeyMapping(unittest.TestCase):
    def test_default_and_auto_are_rx(self):
        self.assertEqual(bm.rx_key("f16"), "rx")
        self.assertEqual(bm.rx_key("auto"), "rx")

    def test_explicit_other_dtypes_suffix_the_key(self):
        self.assertEqual(bm.rx_key("bf16"), "rx-bf16")
        self.assertEqual(bm.rx_key("f32"), "rx-f32")


class Footer(unittest.TestCase):
    def test_error_before_footer_survives(self):
        self.assertEqual(bm.error_text(ERR + FOOTER), ERR.rstrip())

    def test_no_footer_is_unchanged(self):
        self.assertEqual(bm.error_text(ERR), ERR.rstrip())
        self.assertEqual(bm.error_text("Error: boom"), "Error: boom")

    def test_footer_only_is_empty(self):
        self.assertEqual(bm.error_text(FOOTER), "")

    def test_timed_reports_child_error_not_footer(self):
        cmd = [sys.executable, "-c", "import sys; sys.stderr.write('Error: refused\\n'); sys.exit(3)"]
        with self.assertRaises(SystemExit) as cm:
            bm.timed(cmd)
        msg = str(cm.exception.code)
        self.assertIn("Error: refused", msg)
        self.assertNotIn("peak memory footprint", msg)
        self.assertNotIn("maximum resident set size", msg)


if __name__ == "__main__":
    unittest.main()
