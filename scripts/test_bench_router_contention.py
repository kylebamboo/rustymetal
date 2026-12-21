#!/usr/bin/env python3
"""Unit tests for scripts/bench_router_contention.py (stdlib unittest, no GPU, no models).

  python3 -m unittest scripts/test_bench_router_contention.py
"""
import contextlib, http.server, io, json, os, stat, sys, tempfile, threading, types, unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_router_contention as br  # noqa: E402

HEAD = "8efeacdafd605ae30f14639176934894fccd64d3"


def make_executable(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(b"#!/bin/sh\nexit 0\n")
    os.chmod(path, 0o755)


def ps_line(pid, cpu, command):
    return f"{pid:>6} {cpu:>5} {command}"


class TestDirtyTree(unittest.TestCase):
    def _run(self, stdout, returncode=0):
        return types.SimpleNamespace(returncode=returncode, stdout=stdout, stderr="")

    def test_dirty_tree_is_refused_with_exit_2_and_verbatim_message(self):
        dirty = " M scripts/bench_router_contention.py\n?? scratch.txt\n"
        with mock.patch.object(br.subprocess, "run", return_value=self._run(dirty)):
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                with self.assertRaises(SystemExit) as cm:
                    br.require_clean_tree("/repo")
        self.assertEqual(cm.exception.code, 2)
        self.assertIn("refusing to benchmark dirty working tree", err.getvalue())
        self.assertIn("scripts/bench_router_contention.py", err.getvalue())

    def test_clean_tree_passes(self):
        with mock.patch.object(br.subprocess, "run", return_value=self._run("")):
            self.assertEqual(br.require_clean_tree("/repo"), [])

    def test_allow_dirty_overrides_and_records_lines(self):
        dirty = " M scripts/foo.py\n"
        with mock.patch.object(br.subprocess, "run", return_value=self._run(dirty)):
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                lines = br.require_clean_tree("/repo", allow_dirty=True)
        self.assertEqual(lines, [" M scripts/foo.py"])
        self.assertIn("warning: benchmarking a dirty working tree", err.getvalue())

    def test_git_status_invocation_uses_porcelain(self):
        calls = []

        def fake_run(cmd, **kwargs):
            calls.append(cmd)
            return self._run("")

        with mock.patch.object(br.subprocess, "run", side_effect=fake_run):
            br.tree_status("/repo")
        self.assertEqual(calls[0][:4], ["git", "-C", "/repo", "status"])
        self.assertIn("--porcelain", calls[0])

    def test_main_refuses_dirty_tree_before_idle_check_or_binary(self):
        with mock.patch.object(br, "git_head", return_value=HEAD), \
                mock.patch.object(br, "tree_status", return_value=["?? new.txt"]), \
                mock.patch.object(br, "require_idle", side_effect=AssertionError("idle check must not run")), \
                mock.patch.object(br, "ensure_binary", side_effect=AssertionError("binary build must not run")):
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                with self.assertRaises(SystemExit) as cm:
                    br.main([])
        self.assertEqual(cm.exception.code, 2)
        self.assertIn("refusing to benchmark dirty working tree", err.getvalue())


class TestIdleCheck(unittest.TestCase):
    PS = "\n".join([
        ps_line(101, 0.0, "/usr/bin/python3 scripts/bench_router_contention.py --skip-idle-check"),
        ps_line(102, 97.0, "/Users/x/rustymetal/target/release/rustymetal serve --models-config /tmp/m.json"),
        ps_line(103, 55.0, "llama-server -m /models/a.gguf --port 8081"),
        ps_line(104, 100.0, "/usr/bin/rustc --crate-name foo src/lib.rs"),
        ps_line(105, 50.0, "cargo build --release --bin rustymetal"),
        ps_line(106, 0.0, "grep rustymetal"),
        ps_line(107, 0.0, "/bin/zsh -l"),
        ps_line(108, 0.0, "/Applications/LLaMA.app/Contents/MacOS/llama-cli"),
        ps_line(109, 0.0, "/usr/local/bin/rustymetal-gate run"),
    ])

    def test_parse_active_processes_detects_rustymetal_and_llama_server_only(self):
        hits = br.parse_active_processes(self.PS, self_pid=101)
        joined = "\n".join(hits)
        self.assertEqual(len(hits), 2, hits)
        self.assertIn("rustymetal serve", joined)
        self.assertIn("llama-server", joined)
        for ignored in ("bench_router_contention.py", "rustc", "cargo build", "grep", "llama-cli", "rustymetal-gate"):
            self.assertNotIn(ignored, joined)

    def test_parse_active_processes_skips_own_pid(self):
        ps = ps_line(4242, 99.0, "/opt/bin/rustymetal serve") + "\n" + ps_line(4243, 99.0, "llama-server -m x")
        self.assertEqual(len(br.parse_active_processes(ps, self_pid=4242)), 1)

    def test_idle_problems_reports_high_load_and_processes(self):
        self.assertEqual(br.idle_problems(0.5, [], max_load=4.0), [])
        high = br.idle_problems(9.5, [], max_load=4.0)
        self.assertEqual(len(high), 1)
        self.assertIn("load average 9.50 > 4.00", high[0])
        busy = br.idle_problems(0.2, ["123 rustymetal serve"], max_load=4.0)
        self.assertEqual(len(busy), 1)
        self.assertIn("active rustymetal/llama-server processes", busy[0])
        both = br.idle_problems(5.0, ["123 rustymetal serve"], max_load=4.0)
        self.assertEqual(len(both), 2)

    def test_require_idle_refuses_high_load_with_exit_2(self):
        with mock.patch.object(br.os, "getloadavg", return_value=(12.0, 5.0, 4.0)), \
                mock.patch.object(br, "active_processes", return_value=[]):
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                with self.assertRaises(SystemExit) as cm:
                    br.require_idle()
        self.assertEqual(cm.exception.code, 2)
        self.assertIn("refusing to benchmark on a busy machine", err.getvalue())
        self.assertIn("1-min load average 12.00 > 4.00", err.getvalue())
        self.assertIn("--skip-idle-check", err.getvalue())

    def test_require_idle_refuses_active_rustymetal_process(self):
        with mock.patch.object(br.os, "getloadavg", return_value=(0.1, 0.1, 0.1)), \
                mock.patch.object(br, "active_processes", return_value=["99 rustymetal serve"]):
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                with self.assertRaises(SystemExit) as cm:
                    br.require_idle()
        self.assertEqual(cm.exception.code, 2)
        self.assertIn("refusing to benchmark on a busy machine", err.getvalue())
        self.assertIn("rustymetal serve", err.getvalue())

    def test_require_idle_passes_on_idle_machine(self):
        with mock.patch.object(br.os, "getloadavg", return_value=(0.25, 0.3, 0.4)), \
                mock.patch.object(br, "active_processes", return_value=[]):
            info = br.require_idle()
        self.assertEqual(info, {"skipped": False, "load1": 0.25, "max_load": br.LOAD_AVG_MAX})

    def test_skip_idle_check_does_not_probe(self):
        with mock.patch.object(br.os, "getloadavg", side_effect=AssertionError("must not probe")), \
                mock.patch.object(br, "active_processes", side_effect=AssertionError("must not probe")):
            info = br.require_idle(skip=True)
        self.assertTrue(info["skipped"])
        self.assertIsNone(info["load1"])


class TestBinaryCommitVerification(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = self._tmp.name

    def tearDown(self):
        self._tmp.cleanup()

    def _verify_refused(self, binary):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            with self.assertRaises(SystemExit) as cm:
                br.verify_binary(binary, HEAD)
        return cm.exception.code, err.getvalue()

    def test_pinned_constants(self):
        self.assertEqual(br.SCHEMA, "rustymetal-router-contention-v1")
        self.assertEqual(br.STAMP_NAME, "rustymetal-commit")

    def test_commit_matches(self):
        self.assertTrue(br.commit_matches(HEAD, HEAD))
        self.assertTrue(br.commit_matches(HEAD[:7], HEAD))
        self.assertTrue(br.commit_matches(HEAD[:12].upper(), HEAD))
        self.assertFalse(br.commit_matches("deadbeef", HEAD))
        self.assertFalse(br.commit_matches(HEAD[:6], HEAD))  # shorter than 7 is never a match
        self.assertFalse(br.commit_matches("", HEAD))

    def test_sibling_commit_stamp_matching_head_is_accepted(self):
        binary = os.path.join(self.tmp, "bin", "rustymetal")
        make_executable(binary)
        with open(binary + ".commit", "w") as f:
            f.write(HEAD + "\n")
        self.assertEqual(br.binary_commit(binary), HEAD)
        self.assertEqual(br.verify_binary(binary, HEAD), HEAD)

    def test_sibling_commit_stamp_prefix_is_accepted(self):
        binary = os.path.join(self.tmp, "bin", "rustymetal")
        make_executable(binary)
        with open(binary + ".commit", "w") as f:
            f.write(HEAD[:12])
        self.assertEqual(br.verify_binary(binary, HEAD), HEAD)

    def test_mismatched_stamp_is_refused_exit_2(self):
        binary = os.path.join(self.tmp, "bin", "rustymetal")
        make_executable(binary)
        with open(binary + ".commit", "w") as f:
            f.write("deadbeefdeadbeefdeadbeef\n")
        code, err = self._verify_refused(binary)
        self.assertEqual(code, 2)
        self.assertIn("refusing to benchmark unverified rustymetal binary", err)
        self.assertIn("stamp", err)

    def test_target_dir_stamp_is_read_for_release_binary(self):
        target = os.path.join(self.tmp, "tagged-target")
        binary = os.path.join(target, "release", "rustymetal")
        make_executable(binary)
        with open(os.path.join(target, br.STAMP_NAME), "w") as f:
            f.write(HEAD + "\n")
        self.assertEqual(br.binary_commit(binary), HEAD)
        self.assertEqual(br.verify_binary(binary, HEAD), HEAD)

    def test_target_dir_stamp_mismatch_is_refused(self):
        target = os.path.join(self.tmp, "tagged-target")
        binary = os.path.join(target, "release", "rustymetal")
        make_executable(binary)
        with open(os.path.join(target, br.STAMP_NAME), "w") as f:
            f.write("0" * 40 + "\n")
        code, err = self._verify_refused(binary)
        self.assertEqual(code, 2)
        self.assertIn("refusing to benchmark unverified rustymetal binary", err)

    def test_commit_tagged_path_without_stamp_is_accepted(self):
        binary = os.path.join(self.tmp, "target", br.TARGET_SUBDIR, HEAD, "release", "rustymetal")
        make_executable(binary)
        self.assertIsNone(br.binary_commit(binary))
        self.assertEqual(br.verify_binary(binary, HEAD), HEAD)

    def test_shared_target_release_binary_without_stamp_is_refused(self):
        binary = os.path.join(self.tmp, "target", "release", "rustymetal")
        make_executable(binary)
        code, err = self._verify_refused(binary)
        self.assertEqual(code, 2)
        self.assertIn("refusing to benchmark unverified rustymetal binary", err)
        self.assertIn("no commit stamp matching HEAD", err)

    def test_missing_or_non_executable_binary_is_refused(self):
        missing = os.path.join(self.tmp, "nope", "rustymetal")
        code, err = self._verify_refused(missing)
        self.assertEqual(code, 2)
        self.assertIn("rustymetal binary is missing or not executable", err)
        plain = os.path.join(self.tmp, "plain", "rustymetal")
        os.makedirs(os.path.dirname(plain))
        with open(plain, "w") as f:
            f.write("x")
        os.chmod(plain, stat.S_IRUSR | stat.S_IWUSR)
        code, err = self._verify_refused(plain)
        self.assertEqual(code, 2)
        self.assertIn("rustymetal binary is missing or not executable", err)

    def test_ensure_binary_with_bin_path_verifies_without_building(self):
        binary = os.path.join(self.tmp, "bin", "rustymetal")
        make_executable(binary)
        with open(binary + ".commit", "w") as f:
            f.write(HEAD)
        with mock.patch.object(br.subprocess, "run", side_effect=AssertionError("must not build")):
            info = br.ensure_binary(self.tmp, HEAD, binary)
        self.assertEqual(info, {"path": os.path.abspath(binary), "commit": HEAD, "built": False})

    def test_bench_target_dir_is_commit_tagged(self):
        self.assertEqual(br.bench_target_dir("/repo", HEAD),
                         os.path.join("/repo", "target", br.TARGET_SUBDIR, HEAD))

    def test_ensure_binary_builds_into_commit_tagged_target_dir_and_writes_stamp(self):
        calls = []

        def fake_run(cmd, **kwargs):
            calls.append((cmd, kwargs))
            target = cmd[cmd.index("--target-dir") + 1]
            make_executable(os.path.join(target, "release", "rustymetal"))
            return types.SimpleNamespace(returncode=0)

        with mock.patch.object(br.subprocess, "run", side_effect=fake_run), \
                mock.patch.dict(os.environ, {"CARGO_TARGET_DIR": "/shared/target-dev"}):
            info = br.ensure_binary(self.tmp, HEAD)
        expected_target = os.path.join(self.tmp, "target", br.TARGET_SUBDIR, HEAD)
        self.assertEqual(len(calls), 1)
        cmd, kwargs = calls[0]
        self.assertEqual(cmd, ["cargo", "build", "--release", "--bin", "rustymetal",
                               "--target-dir", expected_target])
        self.assertEqual(kwargs["cwd"], self.tmp)
        self.assertNotIn("CARGO_TARGET_DIR", kwargs["env"])
        self.assertEqual(info["path"], os.path.join(expected_target, "release", "rustymetal"))
        self.assertEqual(info["commit"], HEAD)
        self.assertTrue(info["built"])
        with open(os.path.join(expected_target, br.STAMP_NAME)) as f:
            self.assertEqual(f.read().strip(), HEAD)

    def test_ensure_binary_reuses_commit_tagged_build_without_running_cargo(self):
        expected_target = os.path.join(self.tmp, "target", br.TARGET_SUBDIR, HEAD)
        binary = os.path.join(expected_target, "release", "rustymetal")
        make_executable(binary)
        with open(os.path.join(expected_target, br.STAMP_NAME), "w") as f:
            f.write(HEAD + "\n")
        with mock.patch.object(br.subprocess, "run", side_effect=AssertionError("must not rebuild")):
            info = br.ensure_binary(self.tmp, HEAD)
        self.assertEqual(info, {"path": binary, "commit": HEAD, "built": False})

    def test_ensure_binary_rebuilds_when_stamp_is_stale(self):
        expected_target = os.path.join(self.tmp, "target", br.TARGET_SUBDIR, HEAD)
        binary = os.path.join(expected_target, "release", "rustymetal")
        make_executable(binary)
        with open(os.path.join(expected_target, br.STAMP_NAME), "w") as f:
            f.write("0" * 40 + "\n")

        def fake_run(cmd, **kwargs):
            make_executable(binary)
            return types.SimpleNamespace(returncode=0)

        with mock.patch.object(br.subprocess, "run", side_effect=fake_run) as run:
            info = br.ensure_binary(self.tmp, HEAD)
        self.assertEqual(run.call_count, 1)
        self.assertTrue(info["built"])
        with open(os.path.join(expected_target, br.STAMP_NAME)) as f:
            self.assertEqual(f.read().strip(), HEAD)

    def test_ensure_binary_failed_build_exits_nonzero(self):
        with mock.patch.object(br.subprocess, "run", return_value=types.SimpleNamespace(returncode=101)):
            with self.assertRaises(SystemExit) as cm:
                br.ensure_binary(self.tmp, HEAD)
        self.assertNotEqual(cm.exception.code, 0)
        self.assertIn("cargo build failed", str(cm.exception.code))


class TestWaitReady(unittest.TestCase):
    def test_wait_ready_exited_process_reports_rustymetal_serve_diagnostic(self):
        proc = types.SimpleNamespace(poll=lambda: 7, returncode=7)
        with self.assertRaises(SystemExit) as cm:
            br.wait_ready(8080, proc, "/nonexistent/serve.log", 2, timeout_s=5)
        self.assertIn("rustymetal serve exited with status 7 before becoming ready", str(cm.exception.code))

    def test_wait_ready_timeout_reports_rustymetal_serve_diagnostic(self):
        proc = types.SimpleNamespace(poll=lambda: None, returncode=None)
        with self.assertRaises(SystemExit) as cm:
            br.wait_ready(8080, proc, "/nonexistent/serve.log", 2, timeout_s=0)
        self.assertIn("rustymetal serve did not become ready within 0 s", str(cm.exception.code))

    def test_wait_ready_returns_health_when_all_models_ready(self):
        proc = types.SimpleNamespace(poll=lambda: None, returncode=None)
        body = json.dumps({"models_ready": 2, "models_unhealthy": 0})
        with mock.patch.object(br, "http_json", return_value=(200, body)):
            self.assertEqual(br.wait_ready(8080, proc, "/nonexistent/serve.log", 2, timeout_s=5)["models_ready"], 2)


class TestStallExtraction(unittest.TestCase):
    def test_stall_threshold_is_50ms(self):
        self.assertEqual(br.STALL_THRESHOLD_MS, 50.0)

    def test_no_stalls_for_short_gaps(self):
        arrivals = [0.0, 0.010, 0.020, 0.060]
        self.assertEqual(br.stalls_from_arrivals(arrivals), [])

    def test_threshold_is_strictly_greater_than(self):
        self.assertEqual(br.stalls_from_arrivals([0.0, 0.050]), [])
        events = br.stalls_from_arrivals([0.0, 0.0500001])
        self.assertEqual(len(events), 1)
        self.assertGreater(events[0]["duration_ms"], 50.0)

    def test_strict_boundary_is_binary_exact(self):
        arrivals = [0.0, 0.0625]  # exactly 62.5 ms
        self.assertEqual(br.stalls_from_arrivals(arrivals, 62.5), [])
        events = br.stalls_from_arrivals(arrivals, 62.499)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["duration_ms"], 62.5)
        self.assertEqual(events[0]["timestamp"], 0.0625)
        self.assertEqual(events[0]["token_index"], 1)

    def test_events_preserve_chronological_order_of_non_monotonic_durations(self):
        arrivals = [0.0, 0.080, 0.100, 0.300, 0.310, 0.370]
        events = br.stalls_from_arrivals(arrivals)
        self.assertEqual([e["timestamp"] for e in events], [0.080, 0.300, 0.370])
        self.assertEqual([e["token_index"] for e in events], [1, 3, 5])
        self.assertAlmostEqual(events[0]["duration_ms"], 80.0, places=6)
        self.assertAlmostEqual(events[1]["duration_ms"], 200.0, places=6)
        self.assertAlmostEqual(events[2]["duration_ms"], 60.0, places=6)
        self.assertEqual([e["timestamp"] for e in events], sorted(e["timestamp"] for e in events))

    def test_summary_count_max_p95_and_events(self):
        arrivals = [0.0, 0.080, 0.100, 0.300, 0.310, 0.370]
        events = br.stalls_from_arrivals(arrivals)
        summary = br.stall_summary(events)
        self.assertEqual(summary["threshold_ms"], 50.0)
        self.assertEqual(summary["count"], 3)
        self.assertAlmostEqual(summary["max_ms"], 200.0, places=6)
        # nearest-rank p95 of 3 values = ceil(0.95*3)-1 = 2 -> largest
        self.assertAlmostEqual(summary["p95_ms"], 200.0, places=6)
        self.assertEqual(summary["events"], events)

    def test_empty_summary_has_zero_count_max_p95(self):
        summary = br.stall_summary([])
        self.assertEqual(summary, {"threshold_ms": 50.0, "count": 0, "max_ms": 0.0, "p95_ms": 0.0, "events": []})

    def test_p95_nearest_rank(self):
        self.assertEqual(br.p95_ms([]), 0.0)
        self.assertEqual(br.p95_ms([5.0]), 5.0)
        self.assertEqual(br.p95_ms([100.0, 500.0]), 500.0)
        self.assertEqual(br.p95_ms([float(v) for v in range(1, 21)]), 19.0)
        self.assertEqual(br.p95_ms([1.0, 2.0, 3.0, 4.0]), 4.0)


class TestStreamStats(unittest.TestCase):
    def test_exact_arithmetic(self):
        st = br.stream_stats(9.5, [10.0, 10.25, 10.5, 10.75])
        self.assertEqual(st["tokens"], 4)
        self.assertEqual(st["ttft_ms"], 500.0)
        self.assertEqual(st["decode_s"], 0.75)
        self.assertEqual(st["decode_tok_s"], 4.0)
        self.assertEqual(st["wall_s"], 1.25)

    def test_single_token_has_no_decode_rate(self):
        st = br.stream_stats(1.0, [1.5])
        self.assertEqual(st["tokens"], 1)
        self.assertEqual(st["ttft_ms"], 500.0)
        self.assertEqual(st["decode_s"], 0.0)
        self.assertIsNone(st["decode_tok_s"])

    def test_empty_stream(self):
        st = br.stream_stats(1.0, [])
        self.assertEqual(st["tokens"], 0)
        self.assertIsNone(st["ttft_ms"])
        self.assertIsNone(st["decode_tok_s"])


class TestSchema(unittest.TestCase):
    def sample_chunk(self, prefill_chunk=512):
        raw = {
            "prefill_chunk": prefill_chunk,
            "solo_small_decode": [
                {"decode_tok_s": 100.0, "tokens": 512, "ttft_ms": 20.0},
                {"decode_tok_s": 104.0, "tokens": 512, "ttft_ms": 18.0},
            ],
            "uncontended_large_ttft": [{"ttft_ms": 1000.0}, {"ttft_ms": 900.0}],
            "contended": [
                {"small": {"decode_tok_s": 80.0,
                           "stalls": br.stall_summary(br.stalls_from_arrivals([0.0, 0.080, 0.100]))},
                 "large": {"ttft_ms": 1500.0}},
                {"small": {"decode_tok_s": 70.0,
                           "stalls": br.stall_summary(br.stalls_from_arrivals([1.0, 1.010, 1.200]))},
                 "large": {"ttft_ms": 1700.0}},
            ],
        }
        return br.finalize_chunk(raw, 4096, 50.0)

    def sample_doc(self):
        machine = {"commit": HEAD, "cpu": "Apple M3 Ultra", "memory_bytes": 96 * 1024 ** 3, "macos": "15.3.1 (24D70)"}
        binary = {"path": "/repo/target/bench-router-contention/x/release/rustymetal", "commit": HEAD, "built": True}
        config = {"small_model": "/models/s.gguf", "large_model": "/models/l.gguf", "small_alias": "small",
                  "large_alias": "large", "chunks": [256, 512], "repeats": 2, "small_tokens": 512,
                  "large_prompt_tokens": 4096, "stall_threshold_ms": 50.0}
        idle = {"skipped": False, "load1": 0.4, "max_load": 4.0}
        return br.assemble_result(machine, binary, config,
                                  [self.sample_chunk(256), self.sample_chunk(512)], idle,
                                  branch="rmx/router-contention-bench", dirty=[])

    def test_valid_document_has_required_fields_and_round_trips(self):
        doc = self.sample_doc()
        self.assertEqual(br.validate_result(doc), [])
        round_trip = json.loads(json.dumps(doc))
        self.assertEqual(br.validate_result(round_trip), [])
        self.assertEqual(round_trip["schema"], "rustymetal-router-contention-v1")
        for key in ("commit", "cpu", "memory_bytes", "macos", "date", "config", "chunks", "binary"):
            self.assertIn(key, round_trip)
        self.assertEqual(round_trip["commit"], HEAD)
        self.assertEqual(round_trip["memory_bytes"], 96 * 1024 ** 3)
        self.assertEqual(round_trip["macos"], "15.3.1 (24D70)")
        self.assertEqual([c["prefill_chunk"] for c in round_trip["chunks"]], [256, 512])
        ch = round_trip["chunks"][0]
        self.assertEqual(ch["solo_small_decode"]["decode_tok_s"]["n"], 2)
        self.assertEqual(ch["solo_small_decode"]["decode_tok_s"]["median"], 102.0)
        self.assertEqual(ch["uncontended_large_ttft"]["ttft_ms"]["median"], 950.0)
        cont = ch["contended"]
        self.assertEqual(cont["small_decode_tok_s"]["n"], 2)
        self.assertEqual(cont["large_ttft_ms"]["median"], 1600.0)
        stalls = cont["stalls"]
        for key in ("threshold_ms", "count", "max_ms", "p95_ms", "events"):
            self.assertIn(key, stalls)
        self.assertEqual(stalls["threshold_ms"], 50.0)
        self.assertEqual(stalls["count"], 2)
        self.assertEqual([round(e["duration_ms"]) for e in stalls["events"]], [80, 190])
        self.assertIn("timestamp", stalls["events"][0])

    def test_finalize_chunk_concatenates_contended_stalls_in_run_order(self):
        ch = self.sample_chunk()
        stamps = [e["timestamp"] for e in ch["contended"]["stalls"]["events"]]
        self.assertEqual(stamps, [0.080, 1.200])
        self.assertEqual(ch["contended"]["stalls"]["count"], 2)

    def test_missing_field_is_reported(self):
        doc = self.sample_doc()
        del doc["cpu"]
        problems = br.validate_result(doc)
        self.assertTrue(any("$.cpu missing" in p for p in problems), problems)

    def test_wrong_type_is_reported(self):
        doc = self.sample_doc()
        doc["memory_bytes"] = "96GB"
        self.assertTrue(any("$.memory_bytes has the wrong type" in p for p in br.validate_result(doc)))
        doc = self.sample_doc()
        doc["config"]["repeats"] = True  # bool is an int subclass but not an int field
        self.assertTrue(any("$.config.repeats has the wrong type" in p for p in br.validate_result(doc)))
        doc = self.sample_doc()
        doc["chunks"] = {}
        self.assertTrue(any("$.chunks has the wrong type" in p for p in br.validate_result(doc)))

    def test_bad_schema_and_empty_chunks_are_reported(self):
        doc = self.sample_doc()
        doc["schema"] = "other"
        self.assertTrue(any("$.schema must be" in p for p in br.validate_result(doc)))
        doc = self.sample_doc()
        doc["chunks"] = []
        self.assertTrue(any("$.chunks must not be empty" in p for p in br.validate_result(doc)))

    def test_event_duration_at_or_below_threshold_is_reported(self):
        doc = self.sample_doc()
        ev = doc["chunks"][0]["contended"]["stalls"]["events"][0]
        ev["duration_ms"] = 50.0
        problems = br.validate_result(doc)
        self.assertTrue(any("strictly greater than threshold_ms" in p for p in problems), problems)

    def test_out_of_order_stall_timestamps_are_reported(self):
        doc = self.sample_doc()
        events = doc["chunks"][0]["contended"]["stalls"]["events"]
        events[0]["timestamp"], events[1]["timestamp"] = events[1]["timestamp"], events[0]["timestamp"]
        problems = br.validate_result(doc)
        self.assertTrue(any("out of chronological order" in p for p in problems), problems)

    def test_count_and_max_mismatch_are_reported(self):
        doc = self.sample_doc()
        doc["chunks"][0]["contended"]["stalls"]["count"] = 5
        self.assertTrue(any("count must equal len(events)" in p for p in br.validate_result(doc)))
        doc = self.sample_doc()
        doc["chunks"][0]["contended"]["stalls"]["max_ms"] = 1.0
        self.assertTrue(any("max_ms must equal" in p for p in br.validate_result(doc)))
        doc = self.sample_doc()
        doc["chunks"][0]["contended"]["runs"][0]["large"]["ttft_ms"] = "fast"
        self.assertTrue(any("large.ttft_ms has the wrong type" in p for p in br.validate_result(doc)))

    def test_bool_is_rejected_for_number_fields(self):
        doc = self.sample_doc()
        doc["chunks"][0]["prefill_chunk"] = True
        self.assertTrue(any("prefill_chunk has the wrong type" in p for p in br.validate_result(doc)))


class TestMiscHelpers(unittest.TestCase):
    def test_parse_sw_vers(self):
        text = "ProductName:\t\tmacOS\nProductVersion:\t\t15.3.1\nBuildVersion:\t\t24D70\n"
        self.assertEqual(br.parse_sw_vers(text), "15.3.1 (24D70)")
        self.assertEqual(br.parse_sw_vers("ProductVersion:\t14.0\n"), "14.0")
        self.assertEqual(br.parse_sw_vers("garbage"), "")

    def test_commit_matches_and_prefixes(self):
        self.assertTrue(br.commit_matches(HEAD, HEAD))
        self.assertFalse(br.commit_matches("", HEAD))

    def test_parse_args_defaults(self):
        opts = br.parse_args([])
        self.assertEqual(opts["chunks"], [256, 512, 1024, 2048])
        self.assertEqual(opts["repeats"], 3)
        self.assertEqual(opts["tokens"], 512)
        self.assertEqual(opts["prompt_tokens"], 4096)
        self.assertEqual(opts["threshold_ms"], 50.0)
        self.assertEqual(opts["timeout"], 600.0)
        self.assertFalse(opts["allow_dirty"])
        self.assertFalse(opts["skip_idle_check"])
        self.assertIsNone(opts["bin"])
        self.assertEqual(opts["small_model"], br.DEFAULT_SMALL)
        self.assertEqual(opts["large_model"], br.DEFAULT_LARGE)

    def test_parse_args_flags(self):
        opts = br.parse_args(["--allow-dirty", "--skip-idle-check", "--out", "/tmp/o.json", "--bin", "/x/rustymetal",
                              "--chunks", "128,256", "--repeats", "1", "--threshold-ms", "75",
                              "--tokens", "16", "--prompt-tokens", "256", "--timeout", "30"])
        self.assertTrue(opts["allow_dirty"])
        self.assertTrue(opts["skip_idle_check"])
        self.assertEqual(opts["out"], "/tmp/o.json")
        self.assertEqual(opts["bin"], "/x/rustymetal")
        self.assertEqual(opts["chunks"], [128, 256])
        self.assertEqual(opts["repeats"], 1)
        self.assertEqual(opts["threshold_ms"], 75.0)
        self.assertEqual(opts["tokens"], 16)
        self.assertEqual(opts["prompt_tokens"], 256)
        self.assertEqual(opts["timeout"], 30.0)

    def test_parse_args_rejects_bad_values(self):
        for argv in (["--chunks", "0"], ["--chunks", "abc"], ["--repeats", "0"], ["--tokens", "0"],
                     ["--prompt-tokens", "0"], ["--bogus"], ["--out"]):
            with self.subTest(argv=argv):
                with self.assertRaises(SystemExit):
                    br.parse_args(argv)

    def test_router_config_has_both_models_and_chunk(self):
        cfg = br.router_config(8080, "/m/small.gguf", "/m/large.gguf", 1024, 8192)
        self.assertEqual(cfg["host"], "127.0.0.1")
        self.assertEqual(cfg["port"], 8080)
        self.assertTrue(cfg["metrics"])
        self.assertEqual(cfg["defaults"], {"ctx_size": 8192, "slots": 1})
        self.assertEqual([m["alias"] for m in cfg["models"]], ["small", "large"])
        self.assertEqual(cfg["models"][0]["path"], "/m/small.gguf")
        self.assertEqual(cfg["models"][1]["path"], "/m/large.gguf")
        self.assertEqual(cfg["models"][1]["prefill_chunk"], 1024)

    def test_request_bodies_disable_prefix_cache_and_stream(self):
        small = br.small_body("small", "hi", 8)
        self.assertEqual(small["model"], "small")
        self.assertTrue(small["stream"])
        self.assertFalse(small["cache_prompt"])
        self.assertEqual(small["max_tokens"], 8)
        self.assertTrue(small["stream_options"]["include_usage"])
        large = br.large_body("large", "prompt")
        self.assertEqual(large["max_tokens"], 1)
        self.assertTrue(large["stream"])
        self.assertFalse(large["cache_prompt"])

    def test_stats(self):
        self.assertEqual(br.stats([1.0, 3.0, 2.0]), {"n": 3, "median": 2.0, "min": 1.0, "max": 3.0})
        self.assertEqual(br.stats([None, 4.0]), {"n": 1, "median": 4.0, "min": 4.0, "max": 4.0})
        self.assertEqual(br.stats([]), {"n": 0, "median": 0.0, "min": 0.0, "max": 0.0})

    def test_model_path(self):
        self.assertEqual(br.model_path("qwen3-8b"), os.path.join(br.HOME, br.MODELS["qwen3-8b"]))
        self.assertEqual(br.model_path("/abs/model.gguf"), "/abs/model.gguf")

    def test_assemble_result_records_machine_and_binary_fields(self):
        doc = self.sample_doc_for_assemble()
        self.assertEqual(doc["commit"], HEAD)
        self.assertEqual(doc["cpu"], "Apple M3 Ultra")
        self.assertEqual(doc["memory_bytes"], 1)
        self.assertEqual(doc["macos"], "15.3.1 (24D70)")
        self.assertEqual(doc["binary"], {"path": "/bin/rustymetal", "commit": HEAD, "built": False})
        self.assertFalse(doc["idle_check_skipped"])
        self.assertEqual(doc["dirty"], [" M x"])

    def sample_doc_for_assemble(self):
        machine = {"commit": HEAD, "cpu": "Apple M3 Ultra", "memory_bytes": 1, "macos": "15.3.1 (24D70)"}
        binary = {"path": "/bin/rustymetal", "commit": HEAD, "built": False}
        config = {"chunks": [256], "repeats": 1, "stall_threshold_ms": 50.0}
        return br.assemble_result(machine, binary, config, [], {"skipped": False, "load1": 0.1},
                                  branch="b", dirty=[" M x"])


class _FakeStreamHandler(http.server.BaseHTTPRequestHandler):
    def do_POST(self):
        n = int(self.headers.get("Content-Length", "0"))
        self.rfile.read(n)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for line in self.server.lines:
            self.wfile.write(line.encode())
            self.wfile.flush()

    def log_message(self, *args):
        pass


class TestStreamCompletion(unittest.TestCase):
    def _serve(self, lines):
        srv = http.server.HTTPServer(("127.0.0.1", 0), _FakeStreamHandler)
        srv.lines = lines
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        self.addCleanup(srv.shutdown)
        self.addCleanup(srv.server_close)
        return srv.server_address[1]

    def test_parses_text_deltas_usage_and_done(self):
        lines = [
            'data: {"choices":[{"text":"A"}]}\n\n',
            'data: {"choices":[{"text":""}]}\n\n',
            'data: {"choices":[{"text":"B"}]}\n\n',
            'data: {"choices":[{"text":""}],"usage":{"prompt_tokens":10,"completion_tokens":2,"total_tokens":12,"prompt_tokens_details":{"cached_tokens":0}}}\n\n',
            "data: [DONE]\n\n",
        ]
        port = self._serve(lines)
        t0, arrivals, usage = br.stream_completion(port, {"model": "small", "prompt": "x"}, timeout=10)
        self.assertEqual(len(arrivals), 2)
        self.assertTrue(all(a >= t0 for a in arrivals))
        self.assertEqual(usage["completion_tokens"], 2)
        self.assertEqual(usage["prompt_tokens_details"]["cached_tokens"], 0)

    def test_error_chunk_raises(self):
        port = self._serve(['data: {"error":{"message":"boom"}}\n\n', "data: [DONE]\n\n"])
        with self.assertRaises(RuntimeError) as cm:
            br.stream_completion(port, {"model": "small", "prompt": "x"}, timeout=10)
        self.assertIn("boom", str(cm.exception))

    def test_run_contended_records_stalls_and_ttfts(self):
        small_key = {"max_tokens": 4}
        large_key = {"max_tokens": 1}

        def fake_stream(port, body, timeout=600):
            if body is large_key:
                return 100.0, [101.5], {}
            return 100.1, [100.2, 100.21, 100.30], {}

        with mock.patch.object(br, "stream_completion", side_effect=fake_stream):
            out = br.run_contended(1, small_key, large_key, delay_s=0.0, timeout=5)
        self.assertEqual(out["large"]["tokens"], 1)
        self.assertEqual(out["large"]["ttft_ms"], 1500.0)
        self.assertEqual(out["small"]["tokens"], 3)
        stalls = out["small"]["stalls"]
        self.assertEqual(stalls["count"], 1)
        self.assertEqual(stalls["threshold_ms"], 50.0)
        self.assertAlmostEqual(stalls["events"][0]["duration_ms"], 90.0, places=6)


if __name__ == "__main__":
    unittest.main()
