#!/usr/bin/env python3
"""Offline stdlib unittest suite for `scripts/bench_serve_profiles.py` & `scripts/serve_bench_lib.py` (0 GPU).

  python3 -m unittest scripts/test_bench_serve_profiles.py
"""
import contextlib
import http.server
import io
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_serve_profiles as bp  # noqa: E402
import serve_bench_lib as lib  # noqa: E402

HARNESS_SHA = "18d14c7ea8c6de25abf7a2a4b65b548b81f53fe5"
SERVER_SHA = "2f57dee3f57da29ce1e986b5ef4a6ca10a5ff1e7"


def make_executable(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(b"#!/bin/sh\nexit 0\n")
    os.chmod(path, 0o755)
    return path


def run_refused(tc, fn, *args, **kwargs):
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        with tc.assertRaises(SystemExit) as cm:
            fn(*args, **kwargs)
    return cm.exception.code, err.getvalue()


class _MockServer:
    """In-process threaded HTTP/SSE mock server for offline harness tests."""

    def __init__(self, handler_cls):
        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=5)


class TestGuardsAndCliRefusals(unittest.TestCase):
    def _run_res(self, stdout="", returncode=0):
        return types.SimpleNamespace(returncode=returncode, stdout=stdout, stderr="")

    def test_guards_and_cli_refusals_exit_2(self):
        # 1. Dirty git tree refused exit 2; --allow-dirty overrides.
        dirty = " M scripts/bench_serve_profiles.py\n"
        with mock.patch.object(lib.subprocess, "run", return_value=self._run_res(dirty)):
            code, err = run_refused(self, lib.require_clean_tree, "/repo")
        self.assertEqual(code, 2)
        self.assertIn("refusing to benchmark dirty working tree", err)
        with mock.patch.object(lib.subprocess, "run", return_value=self._run_res(dirty)):
            err_buf = io.StringIO()
            with contextlib.redirect_stderr(err_buf):
                self.assertEqual(lib.require_clean_tree("/repo", allow_dirty=True), [" M scripts/bench_serve_profiles.py"])

        # 2. Idle check refuses high load & active rustymetal/llama-server; excludes bench_serve_profiles.py.
        ps_out = "\n".join([
            "   101  0.0 /usr/bin/python3 scripts/bench_serve_profiles.py --scenarios desktop_coexist",
            "   102 95.0 /opt/bin/rustymetal serve -m foo.gguf",
            "   103 40.0 llama-server -m bar.gguf",
            "   104 80.0 cargo build --release",
        ])
        hits = lib.parse_active_processes(ps_out, self_pid=999)
        self.assertEqual(len(hits), 2, hits)
        self.assertNotIn("bench_serve_profiles.py", "\n".join(hits))
        with mock.patch.object(lib.os, "getloadavg", return_value=(9.0, 4.0, 3.0)), \
                mock.patch.object(lib, "active_processes", return_value=[]):
            code, err = run_refused(self, lib.require_idle)
        self.assertEqual(code, 2)
        self.assertIn("refusing to benchmark on a busy machine", err)
        self.assertTrue(lib.require_idle(skip=True)["skipped"])

        # 3. Bad --profile & bad --scenarios exit 2 with exact pinned stderr strings.
        code, err = run_refused(self, bp.parse_args, ["--profile", "turbo"])
        self.assertEqual(code, 2)
        self.assertEqual(
            err.strip(),
            "unknown --profile 'turbo' (expected auto, interactive, code, desktop, team, or batch)",
        )
        code, err = run_refused(self, bp.parse_args, ["--scenarios", "coding_swarm,bogus"])
        self.assertEqual(code, 2)
        self.assertEqual(
            err.strip(),
            "unknown scenario 'bogus' (expected coding_swarm, best_of_n, desktop_coexist, batch_etl)",
        )

        # 3b. KNOWN_MODELS include the *-GGUF/ subdirectories on disk.
        self.assertTrue(lib.resolve_model_path("qwen3-8b").endswith("Qwen3-8B-GGUF/Qwen3-8B-Q6_K.gguf"))
        self.assertTrue(lib.resolve_model_path("gemma4-26b").endswith("Gemma-4-GGUF/gemma-4-26B-A4B-it-Q4_0.gguf"))

        # 4. Missing llama-server exits 2 with exact pinned stderr string.
        missing = "/nonexistent/dir/llama-server"
        code, err = run_refused(self, lib.verify_llama_server, missing)
        self.assertEqual(code, 2)
        self.assertEqual(err.strip(), f"llama-server binary not found: {missing}")

        # 5. Independent --server-bin / --server-sha commit-stamp verification (explicit stamp required).
        with tempfile.TemporaryDirectory() as tmp:
            srv_bin = make_executable(os.path.join(tmp, "release", "rustymetal"))
            # Unstamped binary refused exit 2.
            code, err = run_refused(self, lib.ensure_server_binary, tmp, HARNESS_SHA, srv_bin, SERVER_SHA)
            self.assertEqual(code, 2)
            self.assertIn("no commit stamp matching server-sha", err)
            # Path-only exact-SHA executable (no commit stamp file) MUST be refused exit 2.
            path_only_bin = make_executable(os.path.join(tmp, SERVER_SHA, "release", "rustymetal"))
            code, err = run_refused(self, lib.ensure_server_binary, tmp, HARNESS_SHA, path_only_bin, SERVER_SHA)
            self.assertEqual(code, 2)
            self.assertIn("no commit stamp matching server-sha", err)
            # Divergent 7-char prefix path executable (no commit stamp file) MUST be refused exit 2.
            div_bin = make_executable(os.path.join(tmp, SERVER_SHA[:7] + "ffffffff", "release", "rustymetal"))
            code, err = run_refused(self, lib.ensure_server_binary, tmp, HARNESS_SHA, div_bin, SERVER_SHA)
            self.assertEqual(code, 2)
            self.assertIn("no commit stamp matching server-sha", err)
            # Wrong stamp refused exit 2.
            with open(srv_bin + ".commit", "w") as f:
                f.write("deadbeef12345678\n")
            code, err = run_refused(self, lib.ensure_server_binary, tmp, HARNESS_SHA, srv_bin, SERVER_SHA)
            self.assertEqual(code, 2)
            self.assertIn("!= server-sha", err)
            # Matching --server-sha stamp accepted even when != harness_sha!
            with open(srv_bin + ".commit", "w") as f:
                f.write(SERVER_SHA + "\n")
            info = lib.ensure_server_binary(tmp, HARNESS_SHA, srv_bin, SERVER_SHA)
            self.assertEqual(info["commit"], SERVER_SHA)
            self.assertEqual(info["expected_sha"], SERVER_SHA)
            self.assertFalse(info["built"])
            # --server-sha != harness_sha without --server-bin refused exit 2.
            code, err = run_refused(self, lib.ensure_server_binary, tmp, HARNESS_SHA, None, SERVER_SHA)
            self.assertEqual(code, 2)
            self.assertIn("without --server-bin", err)


class TestTelemetryAndMath(unittest.TestCase):
    def test_percentiles_stalls_and_missing_metrics_null_vs_zero(self):
        self.assertIsNone(lib.percentile_ms([], 95))
        self.assertEqual(lib.percentile_ms([10.0, 20.0, 30.0, 40.0, 100.0], 50), 30.0)
        self.assertEqual(lib.percentile_ms([10.0, 20.0, 30.0, 40.0, 100.0], 95), 100.0)
        st = lib.stalls_summary_from_itl([10.0, 30.0, 30.1, 50.0, 65.0])
        self.assertEqual(st["sse_delta_itl_gt30ms_count"], 3)
        self.assertEqual(st["sse_delta_itl_gt50ms_count"], 1)
        self.assertEqual(st["max_itl_ms"], 65.0)

        # Missing /metrics (e.g. llama-server) emits None (JSON null), never 0.
        d_missing = lib.metrics_delta(None, None)
        for v in d_missing["counters"].values():
            self.assertIsNone(v)
        for v in d_missing["gauges"].values():
            self.assertIsNone(v)

        # Present counters compute exact delta; absent ones stay None.
        before_txt = (
            "# TYPE rustymetal:piggyback_steps_total counter\n"
            "rustymetal:piggyback_steps_total 2\n"
            "rustymetal:decode_stalls_gt30ms_total 1\n"
            "rustymetal:model_piggyback_steps_total{model=\"a\"} 99\n"
        )
        after_txt = (
            "rustymetal:piggyback_steps_total 5\n"
            "rustymetal:decode_stalls_gt30ms_total 1\n"
            "rustymetal:kv_cache_tokens 512\n"
        )
        delta = lib.metrics_delta(lib.parse_prometheus_text(before_txt), lib.parse_prometheus_text(after_txt))
        self.assertEqual(delta["counters"]["piggyback_steps_total"], 3.0)
        self.assertEqual(delta["counters"]["decode_stalls_gt30ms_total"], 0.0)  # real 0 preserved!
        self.assertIsNone(delta["counters"]["radix_trunk_mma_dispatches_total"])  # absent -> None!
        self.assertEqual(delta["gauges"]["kv_cache_tokens"], 512.0)
        self.assertIsNone(delta["gauges"]["radix_trunk_resident_bytes"])

        # Non-rustymetal engine forces rustymetal:* series to None even if baseline exposes matching names.
        llama_forced = lib.metrics_delta(
            lib.parse_prometheus_text(before_txt),
            lib.parse_prometheus_text(after_txt),
            engine="llama-server",
        )
        self.assertTrue(all(v is None for v in llama_forced["counters"].values()))
        self.assertTrue(all(v is None for v in llama_forced["gauges"].values()))

        # RssSampler samples start/end and tracks sampled_peak & sample count.
        with lib.RssSampler(os.getpid(), interval_s=0.05) as rss:
            time.sleep(0.06)
        rs = rss.summary()
        self.assertIsNotNone(rs["sampled_peak"])
        self.assertGreaterEqual(rs["samples"], 2)

        # Parity ratios emit None when either side is None or <= 0.
        self.assertAlmostEqual(lib.parity_ratio(100.0, 50.0), 2.0)
        self.assertIsNone(lib.parity_ratio(None, 50.0))
        self.assertIsNone(lib.parity_ratio(100.0, 0.0))

        # Per-stream interval overlap rejects envelope false positives ([1,2]+[5,6] vs [3,4] == 0.0)
        # AND rejects single-delta / zero-delta decode-tail fabrication.
        a_gap = [
            {"t_start": 0.9, "t_first_delta": 1.0, "t_last_delta": 2.0, "t_end": 2.0, "visible_deltas": 2},
            {"t_start": 4.9, "t_first_delta": 5.0, "t_last_delta": 6.0, "t_end": 6.0, "visible_deltas": 2},
        ]
        self.assertEqual(bp._compute_overlap_s(a_gap, [{"t_start": 3.0, "t_end": 4.0}]), 0.0)
        self.assertAlmostEqual(bp._compute_overlap_s(a_gap, [{"t_start": 1.5, "t_end": 3.5}]), 0.5)
        single_delta = [{"t_start": 0.0, "t_first_delta": 2.0, "t_last_delta": 2.0, "t_end": 5.0, "visible_deltas": 1}]
        zero_delta = [{"t_start": 0.0, "t_first_delta": None, "t_last_delta": None, "t_end": 5.0, "visible_deltas": 0}]
        self.assertEqual(bp._compute_overlap_s(single_delta, [{"t_start": 3.0, "t_end": 4.0}]), 0.0)
        self.assertEqual(bp._compute_overlap_s(zero_delta, [{"t_start": 3.0, "t_end": 4.0}]), 0.0)
        self.assertEqual(bp._compute_concurrent_overlap_s([{"t_start": 0.0, "t_end": 1.0}, {"t_start": 2.0, "t_end": 3.0}]), 0.0)
        self.assertAlmostEqual(bp._compute_concurrent_overlap_s([{"t_start": 0.0, "t_end": 3.0}, {"t_start": 1.0, "t_end": 2.0}]), 1.0)

        # /slots freshness & admission reject empty [], missing is_processing, and non-bool values.
        self.assertFalse(bp._eval_fresh_slot_pool([]))
        self.assertFalse(bp._eval_fresh_slot_pool([{"id": 0}]))
        self.assertFalse(bp._eval_fresh_slot_pool([{"id": 0, "is_processing": 0}]))
        self.assertTrue(bp._eval_fresh_slot_pool([{"id": 0, "is_processing": False}]))
        self.assertFalse(bp._eval_foreground_admitted([]))
        self.assertFalse(bp._eval_foreground_admitted([{"id": 0}]))
        self.assertFalse(bp._eval_foreground_admitted([{"id": 0, "is_processing": 1}]))
        self.assertTrue(bp._eval_foreground_admitted([{"id": 0, "is_processing": True}]))

        # Missing usage.completion_tokens must yield None tok/s (never visible_deltas fallback) & None A/B ratio.
        no_usage_stream = {
            "sse_delta_ttft_ms": 10.0, "sse_delta_itl_ms": [5.0], "visible_deltas": 2,
            "completion_tokens": None, "prompt_token_reuse_tokens": None, "finish_reason": "stop",
        }
        agg_no_usage = bp._aggregate_streams([no_usage_stream], 1.0)
        self.assertEqual(agg_no_usage["output_tokens_source"], "unavailable")
        self.assertIsNone(agg_no_usage["total_output_tokens"])
        self.assertIsNone(agg_no_usage["aggregate_decode_tok_s"])
        self.assertEqual(agg_no_usage["total_visible_deltas"], 2)
        c_no_usage = bp.compute_comparison(
            [{"scenario": "batch_etl", "validity": {"ok": True}, "median_aggregate_decode_tok_s": None,
              "median_sse_delta_ttft_p95_ms": 10.0, "median_sse_delta_itl_p95_ms": 5.0}],
            [{"scenario": "batch_etl", "validity": {"ok": True}, "median_aggregate_decode_tok_s": 50.0,
              "median_sse_delta_ttft_p95_ms": 10.0, "median_sse_delta_itl_p95_ms": 5.0}],
        )
        self.assertIsNone(c_no_usage["parity_ratios"][0]["aggregate_decode_tok_s_ratio"])

        # calibrate_text fails closed if /tokenize returns None after succeeding on unit.
        calls = iter([10, None])
        with mock.patch.object(lib, "tokenize_count", side_effect=lambda _p, _t: next(calls)):
            with self.assertRaises(RuntimeError):
                lib.calibrate_text(12345, 100)


class TestMockSseScenariosAndFailClosed(unittest.TestCase):
    def test_empty_control_chunks_delayed_wave_and_validity(self):
        state = {
            "fg_deltas_when_bg_arrived": None,
            "fg_deltas_emitted": 0,
            "metrics_calls": 0,
            "lock": threading.Lock(),
            "seen_seeds": [],
            "seen_temps": [],
        }

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_GET(self):
                if self.path == "/health":
                    body = b'{"status":"ok"}'
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(body)
                elif self.path == "/slots":
                    body = json.dumps([{"id": 0, "is_processing": state["fg_deltas_emitted"] > 0}]).encode()
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(body)
                elif self.path == "/metrics":
                    with state["lock"]:
                        state["metrics_calls"] += 1
                        n = state["metrics_calls"]
                    pb = 0 if n % 2 == 1 else 2
                    mma = 0 if n % 2 == 1 else 4
                    body = (
                        f"rustymetal:piggyback_steps_total {pb}\n"
                        f"rustymetal:radix_trunk_mma_dispatches_total {mma}\n"
                        "rustymetal:kv_cache_tokens 128\n"
                    ).encode()
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_response(404)
                    self.end_headers()

            def do_POST(self):
                n = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(n).decode())
                if self.path == "/tokenize":
                    toks = list(range(max(1, len(req["content"].split()))))
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(json.dumps({"tokens": toks}).encode())
                    return
                if self.path == "/v1/completions":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    prompt = req.get("prompt", "")
                    max_toks = req.get("max_tokens", 4)
                    is_fg = "unified memory" in prompt
                    with state["lock"]:
                        if "seed" in req:
                            state["seen_seeds"].append(req["seed"])
                        state["seen_temps"].append(req.get("temperature", 0.0))
                        if not is_fg and "[doc " in prompt and state["fg_deltas_when_bg_arrived"] is None:
                            state["fg_deltas_when_bg_arrived"] = state["fg_deltas_emitted"]
                    # Emit comment keepalive + empty control chunk before visible deltas.
                    self.wfile.write(b": keepalive\n\n")
                    self.wfile.write(b'data: {"choices":[{"delta":{},"finish_reason":null}]}\n\n')
                    self.wfile.write(b'data: {"choices":[{"text":"","finish_reason":null}]}\n\n')
                    self.wfile.flush()
                    n_emit = min(max_toks, 10 if is_fg else 4)
                    for i in range(n_emit):
                        time.sleep(0.015 if is_fg else 0.01)
                        chunk = {"choices": [{"text": f"t{i} ", "finish_reason": None}]}
                        self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                        self.wfile.flush()
                        if is_fg:
                            with state["lock"]:
                                state["fg_deltas_emitted"] += 1
                    usage = {
                        "prompt_tokens": 64,
                        "completion_tokens": n_emit + 2,  # intentionally differs from visible deltas to test usage count!
                        "prompt_tokens_details": {"cached_tokens": 32 if req.get("cache_prompt") else 0},
                    }
                    fin = {"choices": [{"text": "", "finish_reason": "length"}], "usage": usage}
                    self.wfile.write(f"data: {json.dumps(fin)}\n\n".encode())
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()

        opts = bp.parse_args([
            "--slots", "4", "--prefix-tokens", "32", "--bg-prompt-tokens", "32",
            "--decode-tokens", "4", "--fg-decode-tokens", "10", "--wave-trigger-deltas", "3",
            "--best-of-n", "3", "--best-of-n-temp", "0.7",
        ])
        with _MockServer(Handler) as srv:
            # 1. desktop_coexist: bg wave fires strictly AFTER >= 3 visible fg deltas and overlaps fg!
            doc_desk = bp.run_desktop_coexist(srv.port, opts)
            self.assertTrue(doc_desk["bg_triggered_by_decode"])
            self.assertGreaterEqual(state["fg_deltas_when_bg_arrived"], 3)
            self.assertTrue(doc_desk["overlap_verified"])
            self.assertEqual(doc_desk["foreground"]["output_tokens_source"], "usage.completion_tokens")
            self.assertEqual(doc_desk["foreground"]["total_output_tokens"], 12)  # from usage, not 10 deltas
            self.assertEqual(doc_desk["foreground"]["finish_reasons"], ["length"])
            ok, reasons = bp.check_scenario_validity(doc_desk)
            self.assertTrue(ok, reasons)

            # 2. best_of_n: distinct seeds + nonzero temp + Slice 3 --require-radix-trunk-mma gate.
            state["seen_seeds"].clear()
            state["seen_temps"].clear()
            doc_bon = bp.run_best_of_n(srv.port, opts)
            self.assertEqual(len(set(doc_bon["seeds"])), 3)
            self.assertGreater(doc_bon["temperature"], 0.0)
            self.assertTrue(doc_bon["shared_prefix_reuse_verified"])
            ok_mma, reasons_mma = bp.check_scenario_validity(doc_bon, require_radix_trunk_mma=True)
            self.assertTrue(ok_mma, reasons_mma)

            # Zero Slice 3 MMA counter MUST fail validity when --require-radix-trunk-mma is set.
            doc_bon["server_metrics_delta"]["counters"]["radix_trunk_mma_dispatches_total"] = 0.0
            ok_zero, reasons_zero = bp.check_scenario_validity(doc_bon, require_radix_trunk_mma=True)
            self.assertFalse(ok_zero)
            self.assertTrue(any("radix_trunk_mma_dispatches_total" in r for r in reasons_zero))

            # 3. coding_swarm & batch_etl scenarios + comparison parity ratios + llama-server null telemetry.
            doc_cs = bp.run_coding_swarm(srv.port, opts)
            self.assertTrue(doc_cs["wave2_triggered_by_decode"])
            self.assertTrue(doc_cs["overlap_verified"])
            self.assertTrue(doc_cs["shared_prefix_reuse_verified"])
            self.assertTrue(bp.check_scenario_validity(doc_cs, require_radix_trunk_mma=True)[0])

            doc_etl = bp.run_batch_etl(srv.port, opts)
            self.assertTrue(doc_etl["overlap_verified"])
            self.assertTrue(bp.check_scenario_validity(doc_etl)[0])

            rmx_sum = [
                bp.summarize_scenario("desktop_coexist", [doc_desk]),
                bp.summarize_scenario("coding_swarm", [doc_cs]),
            ]
            # Simulate llama-server exposing only llamacpp:* (no rustymetal:* series -> all null).
            llama_delta = lib.metrics_delta(
                lib.parse_prometheus_text("llamacpp:prompt_tokens_total 10\n"),
                lib.parse_prometheus_text("llamacpp:prompt_tokens_total 20\n"),
            )
            self.assertTrue(all(v is None for v in llama_delta["counters"].values()))
            self.assertTrue(all(v is None for v in llama_delta["gauges"].values()))
            comp = bp.compute_comparison(rmx_sum, rmx_sum)
            self.assertEqual(len(comp["parity_ratios"]), 2)
            self.assertTrue(comp["parity_ratios"][0]["comparable"])
            self.assertAlmostEqual(comp["parity_ratios"][0]["aggregate_decode_tok_s_ratio"], 1.0)
            self.assertAlmostEqual(comp["parity_ratios"][0]["fg_sse_delta_itl_p95_ms_ratio"], 1.0)
            self.assertNotIn("fg_sse_delta_itl_p95_ms_ratio", comp["parity_ratios"][1])

            # Invalid baseline suppresses ALL numeric parity ratios & surfaces in collect_invalid_scenarios.
            bad_ls = [
                {"scenario": "desktop_coexist", "validity": {"ok": False, "reasons": ["no overlap"]},
                 "median_aggregate_decode_tok_s": 50.0, "median_sse_delta_ttft_p95_ms": 20.0,
                 "median_sse_delta_itl_p95_ms": 10.0, "median_fg_sse_delta_itl_p95_ms": 10.0},
            ]
            comp_bad = bp.compute_comparison(rmx_sum[:1], bad_ls)
            e0 = comp_bad["parity_ratios"][0]
            self.assertFalse(e0["comparable"])
            self.assertTrue(e0["rustymetal_valid"])
            self.assertFalse(e0["llama_server_valid"])
            self.assertIsNone(e0["aggregate_decode_tok_s_ratio"])
            self.assertIsNone(e0["sse_delta_ttft_p95_ms_ratio"])
            self.assertIsNone(e0["sse_delta_itl_p95_ms_ratio"])
            self.assertIsNone(e0["fg_sse_delta_itl_p95_ms_ratio"])
            self.assertEqual(bp.collect_invalid_scenarios(rmx_sum[:1], {"scenarios": bad_ls}), ["llama-server:desktop_coexist"])

            # desktop_coexist on rustymetal MUST fail validity when /slots probes are None, empty [], or missing field.
            for bad_fresh, bad_mid in [
                (None, None),
                (bp._eval_fresh_slot_pool([]), bp._eval_foreground_admitted([{"id": 0, "is_processing": True}])),
                (bp._eval_fresh_slot_pool([{"id": 0}]), bp._eval_foreground_admitted([{"id": 0}])),
            ]:
                doc_bad_slots = dict(doc_desk, fresh_slot_pool=bad_fresh, foreground_admitted_verified=bad_mid)
                ok_ns, reasons_ns = bp.check_scenario_validity(doc_bad_slots, engine="rustymetal")
                self.assertFalse(ok_ns)
                self.assertTrue(any("/slots" in r for r in reasons_ns))

            # Early EOS before wave_trigger_deltas MUST NOT mark triggered_by_decode or launch bg wave.
            early_opts = dict(opts, fg_decode_tokens=2, decode_tokens=2, wave_trigger_deltas=10)
            state["fg_deltas_when_bg_arrived"] = None
            doc_early = bp.run_desktop_coexist(srv.port, early_opts)
            self.assertFalse(doc_early["bg_triggered_by_decode"])
            self.assertIsNone(state["fg_deltas_when_bg_arrived"])
            self.assertEqual(doc_early["background"]["streams"], 0)
            self.assertFalse(bp.check_scenario_validity(doc_early)[0])
            doc_early_cs = bp.run_coding_swarm(srv.port, early_opts)
            self.assertFalse(doc_early_cs["wave2_triggered_by_decode"])
            self.assertFalse(bp.check_scenario_validity(doc_early_cs)[0])

    def test_failed_zero_token_and_truncated_streams_fail_closed(self):
        class BadHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_POST(self):
                n = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(n).decode())
                mode = req.get("prompt")
                if mode == "http500":
                    self.send_response(500)
                    self.end_headers()
                    self.wfile.write(b"boom")
                elif mode == "zero_tok":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    self.wfile.write(b'data: {"choices":[{"text":"","finish_reason":"stop"}],"usage":{"completion_tokens":0}}\n\n')
                    self.wfile.write(b"data: [DONE]\n\n")
                elif mode == "zero_tok_with_text":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    self.wfile.write(b'data: {"choices":[{"text":"hello","finish_reason":"stop"}],"usage":{"completion_tokens":0}}\n\n')
                    self.wfile.write(b"data: [DONE]\n\n")
                elif mode == "truncated":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    self.wfile.write(b'data: {"choices":[{"text":"hi","finish_reason":null}]}\n\n')
                    # Close without [DONE]!

        with _MockServer(BadHandler) as srv:
            for mode, expect in [
                ("http500", "failed (500)"),
                ("zero_tok", "0 tokens"),
                ("zero_tok_with_text", "0 tokens"),
                ("truncated", "truncated"),
            ]:
                with self.assertRaises(RuntimeError) as cm:
                    lib.stream_completion(srv.port, {"prompt": mode, "max_tokens": 4})
                self.assertIn(expect, str(cm.exception))

    def test_child_process_group_cleanup_on_exception(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Spawn a sleeping child in its own process group and force failure during wait_server_ready.
            cmd = [sys.executable, "-c", "import time; time.sleep(60)"]
            srv = lib.ServerProcess(cmd, lib.free_port(), tmp, engine="mock", ready_timeout_s=0.1)
            with mock.patch.object(lib, "wait_server_ready", side_effect=RuntimeError("boom")):
                with self.assertRaises(RuntimeError):
                    with srv:
                        pass
            self.assertIsNotNone(srv.proc)
            self.assertIsNotNone(srv.proc.poll(), "child process must be terminated on __enter__ failure")

            # Popen OSError in ServerProcess.__enter__ deterministically closes self.log fd.
            bad_srv = lib.ServerProcess(["/nonexistent/binary/rmx"], lib.free_port(), tmp, engine="mock")
            with self.assertRaises(OSError):
                with bad_srv:
                    pass
            self.assertIsNone(bad_srv.log)

            # Leader exits while a descendant ignores SIGTERM (SIG_IGN installed before writing pid_file);
            # kill_process_group MUST poll pgid and escalate to SIGKILL to terminate the survivor.
            pid_file = os.path.join(tmp, "grandchild.pid")
            child_code = (
                "import os, signal, time; "
                "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                f"open({pid_file!r} + '.tmp', 'w').write(str(os.getpid())); "
                f"os.replace({pid_file!r} + '.tmp', {pid_file!r}); "
                "time.sleep(60)"
            )
            leader_code = f"import subprocess, sys; subprocess.Popen([sys.executable, '-c', {child_code!r}])"
            leader = subprocess.Popen([sys.executable, "-c", leader_code], start_new_session=True)
            leader.wait(timeout=5)
            deadline = time.monotonic() + 5.0
            while not os.path.exists(pid_file) and time.monotonic() < deadline:
                time.sleep(0.02)
            self.assertTrue(os.path.exists(pid_file), "descendant did not signal SIG_IGN readiness")
            with open(pid_file) as f:
                child_pid = int(f.read().strip())
            try:
                os.kill(child_pid, 0)  # confirm descendant is alive after leader exited
                lib.kill_process_group(leader, timeout_s=0.15, poll_interval_s=0.02)
                with self.assertRaises(ProcessLookupError):
                    os.kill(child_pid, 0)
            finally:
                with contextlib.suppress(ProcessLookupError):
                    os.kill(child_pid, signal.SIGKILL)


if __name__ == "__main__":
    unittest.main()
