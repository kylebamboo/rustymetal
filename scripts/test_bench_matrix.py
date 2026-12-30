#!/usr/bin/env python3
"""Unit tests for `scripts/bench_matrix.py` (stdlib unittest; no GPU, no model files): the
rustymetal result-file key mapping of `--kv-dtype`, the `--attn auto` default and the resolved
`kv_dtype_resolved` / `attn_resolved` fields of the load line, and the `/usr/bin/time -l` footer
stripping in failure reports. Run: `python3 scripts/test_bench_matrix.py`."""

import inspect
import os
import sys
from types import SimpleNamespace
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_matrix as bm
import bench_kv_matrix as kv_matrix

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


class AttnAuto(unittest.TestCase):
    def test_cmd_rx_defaults_to_attn_auto(self):
        self.assertEqual(inspect.signature(bm.cmd_rx).parameters["attn"].default, "auto")

    def test_main_rx_passes_attn_auto_and_kv_auto_by_default(self):
        with mock.patch.object(bm, "cmd_rx") as cmd_rx:
            argv = sys.argv
            sys.argv = ["bench_matrix.py", "rx", "qwen4"]
            try:
                bm.main()
            finally:
                sys.argv = argv
        cmd_rx.assert_called_once()
        args = cmd_rx.call_args.args
        self.assertEqual(args[0], "qwen4")
        self.assertEqual(cmd_rx.call_args.kwargs, {})  # cmd_rx is called positionally
        self.assertEqual(args[2], "auto")  # kv
        self.assertEqual(args[4], "auto")  # attn
        self.assertIsNone(args[5])  # commit

    def test_main_rx_explicit_attn_overrides_auto(self):
        with mock.patch.object(bm, "cmd_rx") as cmd_rx:
            argv = sys.argv
            sys.argv = ["bench_matrix.py", "rx", "qwen4", "--attn", "exact"]
            try:
                bm.main()
            finally:
                sys.argv = argv
        self.assertEqual(cmd_rx.call_args.args[4], "exact")

    def test_load_line_records_attn_and_kv_resolved(self):
        line = "RESULT kind=load secs=1.25 kv_dtype=bf16 attn=exact"
        self.assertEqual(bm.result_fields(line), {"kind": "load", "secs": "1.25", "kv_dtype": "bf16", "attn": "exact"})
        self.assertEqual(
            bm.resolved_fields(bm.result_fields(line)),
            {"kv_dtype_resolved": "bf16", "attn_resolved": "exact"},
        )
        # a load line without `attn=` (an older binary) records only the KV dtype
        self.assertEqual(bm.resolved_fields(bm.result_fields("RESULT kind=load secs=1.00 kv_dtype=default")), {"kv_dtype_resolved": "default"})
        self.assertEqual(bm.resolved_fields(bm.result_fields("RESULT kind=load secs=1.00 kv_dtype=f16 attn=flash"))["attn_resolved"], "flash")
        # non-load lines carry no resolved dtype/attn fields; non-RESULT lines parse to None
        self.assertEqual(bm.resolved_fields(bm.result_fields("RESULT kind=pp ctx=512 rep=0 tps=100.00")), {})
        self.assertIsNone(bm.result_fields("PROFILE pp ctx=512 total_ms=1.00"))


class KvMatrixDispatch(unittest.TestCase):
    def test_dyadic_requires_decode_attention_instead_of_prefill_seal(self):
        args = SimpleNamespace(context=32768, bench_bin="bench_matrix", steps=1, reps=1, corpus=None)
        base = (
            "RESULT kind=kv_config kv_quant=none dyadic_top_k=256 loop_passes=0\n"
            "RESULT kind=tg ctx=32768 tps=39.62\n"
            "PROFILE pp ctx=512 t1_mla_dyadic_seal 47 nodes 2.540 ms\n"
        )
        for kernel, status in [
            ("t1_mla_attn", "dispatch-error"),
            ("t1_mla_dyadic_attn", "measured"),
            ("t1_mla_dyadic_attend", "measured"),
        ]:
            with self.subTest(kernel=kernel):
                row = {"mode": "mla-dyadic", "path": "model.gguf", "loop_passes": None}
                profile = f"PROFILE tg ctx=32768 {kernel} 47 nodes 12.996 ms\n"
                with mock.patch.object(kv_matrix, "timed", return_value=(base + profile, 22.0)):
                    kv_matrix.run_arm(row, args)
                self.assertEqual(row["status"], status)
                self.assertEqual(row["results"][1]["tps"], "39.62")

    def test_quality_oserror_classifies_as_quality_error(self):
        args = SimpleNamespace(
            context=32768, bench_bin="bench_matrix", quality_bin="missing_kv_quality",
            steps=1, reps=1, corpus="corpus.txt",
        )
        base = (
            "RESULT kind=kv_config kv_quant=q8 dyadic_top_k=0 loop_passes=0\n"
            "RESULT kind=tg ctx=32768 tps=45.00\n"
        )
        row = {"mode": "q8", "path": "model.gguf", "loop_passes": None}
        with mock.patch.object(kv_matrix, "timed", side_effect=[(base, 12.0), OSError("missing binary")]):
            kv_matrix.run_arm(row, args)
        self.assertEqual(row["status"], "quality-error")
        self.assertIn("missing binary", row["quality_error"])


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

    def test_timed_allows_static_cold_swap_above_30gb(self):
        cmd = [sys.executable, "-c", "import time; time.sleep(0.05); print('ok')"]
        with mock.patch.object(bm, "swap_gb", return_value=32.1):
            stdout, _ = bm.timed(cmd)
        self.assertEqual(stdout.strip(), "ok")


class MinimalPathSysctl(unittest.TestCase):
    def test_sysctl_bin_falls_back_when_missing_from_path(self):
        with mock.patch.dict(os.environ, {"PATH": "/usr/bin:/bin"}):
            self.assertEqual(bm.sysctl_bin(), "/usr/sbin/sysctl")
        with mock.patch.object(bm.shutil, "which", return_value="/custom/bin/sysctl"):
            self.assertEqual(bm.sysctl_bin(), "/custom/bin/sysctl")

    def test_swap_gb_uses_fallback_path_and_preserves_parse_error(self):
        with mock.patch.dict(os.environ, {"PATH": "/usr/bin:/bin"}):
            with mock.patch.object(
                bm.subprocess,
                "run",
                return_value=SimpleNamespace(stdout="vm.swapusage: total = 2048.00M  used = 512.00M  free = 1536.00M\n"),
            ) as run:
                self.assertAlmostEqual(bm.swap_gb(), 0.512)
            self.assertEqual(run.call_args.args[0], ["/usr/sbin/sysctl", "vm.swapusage"])

            with mock.patch.object(
                bm.subprocess,
                "run",
                return_value=SimpleNamespace(stdout="vm.swapusage: total = 4.00G  used = 1.25G  free = 2.75G\n"),
            ):
                self.assertAlmostEqual(bm.swap_gb(), 1.25)

            with mock.patch.object(
                bm.subprocess,
                "run",
                return_value=SimpleNamespace(stdout="unexpected output\n"),
            ):
                with self.assertRaises(SystemExit) as cm:
                    bm.swap_gb()
            self.assertIn("cannot parse `sysctl vm.swapusage`", str(cm.exception.code))

    def test_machine_uses_sysctl_fallback_under_minimal_path(self):
        with mock.patch.dict(os.environ, {"PATH": "/usr/bin:/bin"}):
            with mock.patch.object(
                bm.subprocess,
                "run",
                side_effect=[
                    SimpleNamespace(stdout="Apple M3 Ultra\n"),
                    SimpleNamespace(stdout="15.3\n"),
                ],
            ) as run:
                info = bm.machine(commit="7ec871f0")
        self.assertEqual(run.call_args_list[0].args[0], ("/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"))
        self.assertEqual(info["chip"], "Apple M3 Ultra")
        self.assertEqual(info["os"], "15.3")
        self.assertEqual(info["rustymetal"], "7ec871f0")

    def test_swap_gb_live_under_minimal_path(self):
        if not os.path.isfile("/usr/sbin/sysctl"):
            self.skipTest("/usr/sbin/sysctl not present on this host")
        with mock.patch.dict(os.environ, {"PATH": "/usr/bin:/bin"}):
            gb = bm.swap_gb()
        self.assertIsInstance(gb, float)
        self.assertGreaterEqual(gb, 0.0)


if __name__ == "__main__":
    unittest.main()
