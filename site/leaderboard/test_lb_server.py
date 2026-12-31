#!/usr/bin/env python3
"""Unit & integration test suite for `site/leaderboard/{lb_server.py,sync_history.py}`."""

from __future__ import annotations

import copy
import hashlib
import http.client
import ipaddress
import json
import os
import pathlib
import re
import socket
import sqlite3
import stat
import sys
import tempfile
import threading
import unittest
from typing import Any

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import lb_server  # noqa: E402
import sync_history  # noqa: E402

# Pinned cross-language golden vectors (reusable verbatim in `crates/rustymetal/tests/bench_share.rs`)
GOLDEN_EVAL_SHA256 = "21de8577af950ba77ceabb3cd36cc53da312b9452c1058e51177c95def8d09f6"
GOLDEN_PAYLOAD_SHA256 = "ed369968dd603a2a1cf30ffdb1388f8c4e3cfaca616f24019944b185c58bbc9d"
GOLDEN_CANONICAL_JSON = (
    '{"client_ts":1766400000,'
    '"engine":{"exec_mode":"fast","git_sha":"d211413c4899a5d1a5f5622cfc66fba0b93eca5a",'
    '"kv_quant":"f16","rustymetal_version":"0.4.0","spec_mode":"none"},'
    '"eval":{"eval_sha256":"21de8577af950ba77ceabb3cd36cc53da312b9452c1058e51177c95def8d09f6",'
    '"gates":['
    '{"elapsed_ms":780.125,"gate_id":"code","output_sha256":"' + ("1" * 64) + '","passed":1,"suite_version":"eval-v1","tokens_generated":64},'
    '{"elapsed_ms":390.000,"gate_id":"math","output_sha256":"' + ("2" * 64) + '","passed":1,"suite_version":"eval-v1","tokens_generated":31},'
    '{"elapsed_ms":1205.500,"gate_id":"niah","output_sha256":"' + ("3" * 64) + '","passed":1,"suite_version":"eval-v1","tokens_generated":16},'
    '{"elapsed_ms":512.375,"gate_id":"tool_call","output_sha256":"' + ("4" * 64) + '","passed":1,"suite_version":"eval-v1","tokens_generated":42}],'
    '"passed":4,"suite_version":"eval-v1","total":4},'
    '"hardware":{"chip":"Apple M3 Ultra","gpu_cores":60,"macos_version":"15.4","model_id":"Mac15,14","ram_gb":96},'
    '"metrics":{"ctx_len":8192,"decode_long_tps":68.250,"decode_tps":75.412,"hot_ttft_ms":14.500,"llama_cpp_ratio":0.975,"peak_rss_mb":5038.080,"prefill_tps":907.680,"swap_mb":0.000},'
    '"model":{"active_bytes":5030000000,"file_bytes":5030000000,"format":"gguf","model_family":"qwen3","model_name":"Qwen3-8B-Q4_K_M","quant":"Q4_K_M"},'
    '"provenance_tier":"community_cli","schema_version":"rustymetal-lb-v1"}'
)

GOLDEN_NULL_AND_FAILED_GATE_EVAL_SHA256 = "76703027f41373c27a00102020dbb57f6d926061f250fc70caf759cd2a44988f"
GOLDEN_NULL_AND_FAILED_GATE_PAYLOAD_SHA256 = "50eb3d7b71bef0626f0dc8f975cf893baf98b1720c44668081a32b22cd6a8bc8"
GOLDEN_NULL_AND_FAILED_GATE_CANONICAL_JSON = (
    '{"client_ts":1766400000,'
    '"engine":{"exec_mode":"fast","git_sha":"d211413c4899a5d1a5f5622cfc66fba0b93eca5a",'
    '"kv_quant":"f16","rustymetal_version":"0.4.0","spec_mode":"none"},'
    '"eval":{"eval_sha256":"76703027f41373c27a00102020dbb57f6d926061f250fc70caf759cd2a44988f",'
    '"gates":['
    '{"elapsed_ms":780.125,"gate_id":"code","output_sha256":"' + ("1" * 64) + '","passed":1,"suite_version":"eval-v1","tokens_generated":64},'
    '{"elapsed_ms":390.000,"gate_id":"math","output_sha256":"' + ("2" * 64) + '","passed":1,"suite_version":"eval-v1","tokens_generated":31},'
    '{"elapsed_ms":1205.500,"gate_id":"niah","output_sha256":"' + ("3" * 64) + '","passed":1,"suite_version":"eval-v1","tokens_generated":16},'
    '{"elapsed_ms":512.375,"gate_id":"tool_call","output_sha256":"' + ("4" * 64) + '","passed":0,"suite_version":"eval-v1","tokens_generated":42}],'
    '"passed":3,"suite_version":"eval-v1","total":4},'
    '"hardware":{"chip":"Apple M3 Ultra","gpu_cores":60,"macos_version":"15.4","model_id":"Mac15,14","ram_gb":96},'
    '"metrics":{"ctx_len":8192,"decode_long_tps":null,"decode_tps":75.412,"hot_ttft_ms":null,"llama_cpp_ratio":null,"peak_rss_mb":5038.080,"prefill_tps":907.680,"swap_mb":0.000},'
    '"model":{"active_bytes":5030000000,"file_bytes":5030000000,"format":"gguf","model_family":"qwen3","model_name":"Qwen3-8B-Q4_K_M","quant":"Q4_K_M"},'
    '"provenance_tier":"community_cli","schema_version":"rustymetal-lb-v1"}'
)


def make_valid_payload() -> dict[str, Any]:
    return {
        "schema_version": "rustymetal-lb-v1",
        "client_ts": 1766400000,
        "provenance_tier": "community_cli",
        "hardware": {"chip": "Apple M3 Ultra", "model_id": "Mac15,14", "ram_gb": 96, "macos_version": "15.4", "gpu_cores": 60},
        "engine": {"rustymetal_version": "0.4.0", "git_sha": "d211413c4899a5d1a5f5622cfc66fba0b93eca5a", "exec_mode": "fast", "kv_quant": "f16", "spec_mode": "none"},
        "model": {"model_name": "Qwen3-8B-Q4_K_M", "model_family": "qwen3", "quant": "Q4_K_M", "format": "gguf", "file_bytes": 5030000000, "active_bytes": 5030000000},
        "metrics": {"decode_tps": 75.412, "decode_long_tps": 68.25, "prefill_tps": 907.68, "ctx_len": 8192, "hot_ttft_ms": 14.5, "peak_rss_mb": 5038.08, "swap_mb": -0.0, "llama_cpp_ratio": 0.975},
        "eval": {
            "suite_version": "eval-v1",
            "passed": 4,
            "total": 4,
            "eval_sha256": GOLDEN_EVAL_SHA256,
            "gates": [
                {"gate_id": "code", "suite_version": "eval-v1", "passed": 1, "tokens_generated": 64, "elapsed_ms": 780.125, "output_sha256": "1" * 64},
                {"gate_id": "math", "suite_version": "eval-v1", "passed": 1, "tokens_generated": 31, "elapsed_ms": 390.0, "output_sha256": "2" * 64},
                {"gate_id": "niah", "suite_version": "eval-v1", "passed": 1, "tokens_generated": 16, "elapsed_ms": 1205.5, "output_sha256": "3" * 64},
                {"gate_id": "tool_call", "suite_version": "eval-v1", "passed": 1, "tokens_generated": 42, "elapsed_ms": 512.375, "output_sha256": "4" * 64},
            ],
        },
        "payload_sha256": GOLDEN_PAYLOAD_SHA256,
    }


def resign_payload(payload: dict[str, Any]) -> dict[str, Any]:
    p = copy.deepcopy(payload)
    if p["eval"]["total"] == 4 and len(p["eval"]["gates"]) == 4:
        p["eval"]["passed"] = sum(int(g["passed"]) for g in p["eval"]["gates"] if type(g.get("passed")) is int)
        p["eval"]["eval_sha256"] = lb_server.compute_eval_sha256(p["eval"]["gates"])
    fkeys = {"decode_tps", "decode_long_tps", "prefill_tps", "hot_ttft_ms", "peak_rss_mb", "swap_mb", "llama_cpp_ratio"}
    c_metrics = {
        k: (lb_server.CanonFloat(float(v)) if k in fkeys and v is not None and type(v) in (int, float) else v)
        for k, v in p["metrics"].items()
    }
    c_gates = sorted(
        [
            {**g, "elapsed_ms": lb_server.CanonFloat(float(g["elapsed_ms"])) if type(g.get("elapsed_ms")) in (int, float) else g.get("elapsed_ms")}
            for g in p["eval"]["gates"]
        ],
        key=lambda item: str(item.get("gate_id", "")),
    )
    c_doc = {k: v for k, v in p.items() if k not in ("payload_sha256", "metrics", "eval")}
    c_doc["metrics"] = c_metrics
    c_doc["eval"] = {**p["eval"], "gates": c_gates}
    p["payload_sha256"] = lb_server.compute_payload_sha256(c_doc)
    return p


class CanonicalGoldenVectorsTests(unittest.TestCase):
    def test_golden_canonical_negative_zero_normalization(self) -> None:
        self.assertEqual(lb_server.fmt_f64_3dp(-0.0), "0.000")
        self.assertEqual(lb_server.fmt_f64_3dp(-0.0004), "0.000")
        self.assertEqual(lb_server.fmt_f64_3dp(-1e-12), "0.000")
        self.assertEqual(lb_server.fmt_f64_3dp(-0.0006), "-0.001")
        self.assertEqual(lb_server.canonical_json({"z": -0.0, "a": -0.0001}), '{"a":0.000,"z":0.000}')

    def test_golden_canonical_tie_to_even_3dp(self) -> None:
        self.assertEqual(lb_server.fmt_f64_3dp(16.0), "16.000")
        self.assertEqual(lb_server.fmt_f64_3dp(0.125), "0.125")
        self.assertEqual(lb_server.fmt_f64_3dp(0.0625), "0.062")  # exact dyadic tie -> even
        self.assertEqual(lb_server.fmt_f64_3dp(0.1875), "0.188")  # exact dyadic tie -> even
        self.assertEqual(lb_server.fmt_f64_3dp(0.3125), "0.312")  # exact dyadic tie -> even
        self.assertEqual(lb_server.fmt_f64_3dp(0.4375), "0.438")  # exact dyadic tie -> even
        self.assertEqual(lb_server.fmt_f64_3dp(1.0005), "1.000")
        self.assertEqual(lb_server.fmt_f64_3dp(0.0025), "0.003")

    def test_golden_canonical_unicode_and_sorted_keys(self) -> None:
        doc = {"z_quote": 'say "hi" \\ ok', "a_utf8": "Apple M4 Max · テスト 🚀", "m_int": 96, "b_flt": 3.5}
        expected = '{"a_utf8":"Apple M4 Max · テスト 🚀","b_flt":3.500,"m_int":96,"z_quote":"say \\"hi\\" \\\\ ok"}'
        self.assertEqual(lb_server.canonical_json(doc), expected)
        with self.assertRaises(ValueError):
            lb_server.canonical_json({"bad": "line1\nline2"})

    def test_golden_eval_sha256_vector(self) -> None:
        shuffled = list(reversed(copy.deepcopy(make_valid_payload()["eval"]["gates"])))
        for g in shuffled:
            g["elapsed_ms"] = 99999.999
        self.assertEqual(lb_server.compute_eval_sha256(shuffled), GOLDEN_EVAL_SHA256)
        preimage = (
            "rustymetal-eval-v1\n"
            f"eval-v1|code|1|64|{'1' * 64}\n"
            f"eval-v1|math|1|31|{'2' * 64}\n"
            f"eval-v1|niah|1|16|{'3' * 64}\n"
            f"eval-v1|tool_call|1|42|{'4' * 64}\n"
        )
        self.assertEqual(hashlib.sha256(preimage.encode("utf-8")).hexdigest(), GOLDEN_EVAL_SHA256)

    def test_golden_full_payload_sha256_vector_and_recanonicalization(self) -> None:
        p = make_valid_payload()
        canon_tree, rec = lb_server.validate_and_canonicalize(p)
        self.assertEqual(lb_server.canonical_json(canon_tree), GOLDEN_CANONICAL_JSON)
        self.assertEqual(hashlib.sha256(GOLDEN_CANONICAL_JSON.encode("utf-8")).hexdigest(), GOLDEN_PAYLOAD_SHA256)
        self.assertEqual(rec["payload_sha256"], GOLDEN_PAYLOAD_SHA256)
        self.assertEqual(rec["id"], GOLDEN_PAYLOAD_SHA256[:16])

        raw_alt = (
            '{"payload_sha256":"' + GOLDEN_PAYLOAD_SHA256 + '",'
            '"schema_version":"rustymetal-lb-v1","provenance_tier":"community_cli","client_ts":1766400000,'
            '"hardware":{"ram_gb":96,"gpu_cores":60,"chip":"Apple M3 Ultra","model_id":"Mac15,14","macos_version":"15.4"},'
            '"engine":{"spec_mode":"none","kv_quant":"f16","exec_mode":"fast","rustymetal_version":"0.4.0","git_sha":"d211413c4899a5d1a5f5622cfc66fba0b93eca5a"},'
            '"model":{"quant":"Q4_K_M","model_name":"Qwen3-8B-Q4_K_M","model_family":"qwen3","format":"gguf","file_bytes":5030000000,"active_bytes":5030000000},'
            '"metrics":{"swap_mb":0,"prefill_tps":907.68000,"peak_rss_mb":5038.08,"llama_cpp_ratio":0.9750,"hot_ttft_ms":14.50000,"decode_tps":7.5412e1,"decode_long_tps":68.25,"ctx_len":8192},'
            '"eval":' + json.dumps(p["eval"]) + "}"
        ).encode("utf-8")
        _, rec_alt = lb_server.validate_and_canonicalize(lb_server._scan_json_depth_and_parse(raw_alt))
        self.assertEqual(rec_alt["payload_sha256"], GOLDEN_PAYLOAD_SHA256)

    def test_golden_null_optional_metrics_and_failed_gate_vector(self) -> None:
        p = make_valid_payload()
        p["metrics"]["decode_long_tps"] = None
        p["metrics"]["hot_ttft_ms"] = None
        p["metrics"]["llama_cpp_ratio"] = None
        p["eval"]["gates"][3]["passed"] = 0
        p["eval"]["passed"] = 3
        p["eval"]["eval_sha256"] = GOLDEN_NULL_AND_FAILED_GATE_EVAL_SHA256
        p["payload_sha256"] = GOLDEN_NULL_AND_FAILED_GATE_PAYLOAD_SHA256
        # Permute gates in wire input to verify canonicalization sorts gates alongside null metrics.
        p["eval"]["gates"] = list(reversed(p["eval"]["gates"]))
        canon_tree, rec = lb_server.validate_and_canonicalize(p)
        self.assertEqual(lb_server.canonical_json(canon_tree), GOLDEN_NULL_AND_FAILED_GATE_CANONICAL_JSON)
        self.assertEqual(
            hashlib.sha256(GOLDEN_NULL_AND_FAILED_GATE_CANONICAL_JSON.encode("utf-8")).hexdigest(),
            GOLDEN_NULL_AND_FAILED_GATE_PAYLOAD_SHA256,
        )
        self.assertEqual(rec["eval_sha256"], GOLDEN_NULL_AND_FAILED_GATE_EVAL_SHA256)
        self.assertEqual(rec["payload_sha256"], GOLDEN_NULL_AND_FAILED_GATE_PAYLOAD_SHA256)
        self.assertEqual(rec["eval_passed"], 3)


class _SocketPairHTTPConnection(http.client.HTTPConnection):
    """In-process `HTTPConnection` via `socket.socketpair()` when OS sandbox blocks TCP connect."""

    def __init__(self, server: lb_server.LeaderboardHTTPServer, timeout: float = 5.0) -> None:
        super().__init__("127.0.0.1", 8787, timeout=timeout)
        self._lb_server = server

    def connect(self) -> None:
        cli_sock, srv_sock = socket.socketpair()
        cli_sock.settimeout(self.timeout)
        self.sock = cli_sock
        self._lb_server.process_request(srv_sock, ("127.0.0.1", 54321))


class LeaderboardServerIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_dir = pathlib.Path(self._tmpdir.name) / "lb_state"
        self.db_path = self.db_dir / "leaderboard.db"
        self._clock = [1766400000.0]
        self.db = lb_server.LeaderboardDB(self.db_path, now_fn=lambda: self._clock[0])
        self._use_socketpair = False
        self._thread: threading.Thread | None = None
        try:
            self.server = lb_server.LeaderboardHTTPServer(("127.0.0.1", 0), self.db)
            self.port = self.server.server_address[1]
            self._thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
            self._thread.start()
            probe = socket.create_connection(("127.0.0.1", self.port), timeout=1.0)
            probe.close()
        except PermissionError:
            if hasattr(self, "server"):
                if self._thread is not None:
                    self.server.shutdown()
                    self._thread.join(timeout=1.0)
                self.server.server_close()
            self._use_socketpair = True
            self.port = 8787
            self.server = lb_server.LeaderboardHTTPServer.__new__(lb_server.LeaderboardHTTPServer)
            self.server.db = self.db
            self.server.web_root = lb_server.DEFAULT_WEB_ROOT
            self.server._worker_sem = threading.Semaphore(lb_server.WORKER_SEMAPHORE_LIMIT)
            self.server.RequestHandlerClass = lb_server.LeaderboardRequestHandler
        self._ip_seq = 1

    def tearDown(self) -> None:
        if not self._use_socketpair:
            self.server.shutdown()
            self.server.server_close()
            if self._thread is not None:
                self._thread.join(timeout=3.0)
        self._tmpdir.cleanup()

    def _open_conn(self) -> http.client.HTTPConnection:
        if self._use_socketpair:
            return _SocketPairHTTPConnection(self.server, timeout=5.0)
        return http.client.HTTPConnection("127.0.0.1", self.port, timeout=5.0)

    def _next_ip(self) -> str:
        n = self._ip_seq
        self._ip_seq += 1
        return f"198.51.{100 + (n // 250)}.{(n % 250) + 1}"

    def _request(
        self, method: str, path: str, *, body: bytes | None = None,
        headers: dict[str, str] | None = None, auto_ip: bool = True,
    ) -> tuple[int, dict[str, str], bytes]:
        conn = self._open_conn()
        try:
            hdrs = dict(headers or {})
            if auto_ip and "X-Real-IP" not in hdrs:
                hdrs["X-Real-IP"] = self._next_ip()
            conn.request(method, path, body=body, headers=hdrs)
            resp = conn.getresponse()
            return resp.status, {k.lower(): v for k, v in resp.getheaders()}, resp.read()
        finally:
            conn.close()

    def _post_json(self, payload: Any, *, ip: str | None = None) -> tuple[int, dict[str, str], dict[str, Any]]:
        hdrs = {"Content-Type": "application/json"}
        if ip is not None:
            hdrs["X-Real-IP"] = ip
        st, rh, raw = self._request("POST", "/api/v1/leaderboard", body=json.dumps(payload).encode("utf-8"), headers=hdrs)
        return st, rh, json.loads(raw.decode("utf-8"))

    def test_body_16385_bytes_returns_413(self) -> None:
        oversized = b"{" + b" " * 16383 + b"}"
        self.assertEqual(len(oversized), 16385)
        st, _, raw = self._request("POST", "/api/v1/leaderboard", body=oversized, headers={"Content-Type": "application/json"})
        self.assertEqual(st, 413)
        self.assertEqual(json.loads(raw.decode("utf-8")), {"error": "payload_too_large", "max_bytes": 16384})

        conn = self._open_conn()
        try:
            conn.putrequest("POST", "/api/v1/leaderboard")
            conn.putheader("Content-Length", "1048576")
            conn.putheader("X-Real-IP", self._next_ip())
            conn.endheaders()
            resp = conn.getresponse()
            self.assertEqual(resp.status, 413)
            self.assertEqual(json.loads(resp.read().decode("utf-8")), {"error": "payload_too_large", "max_bytes": 16384})
        finally:
            conn.close()

    def test_transfer_encoding_chunked_returns_411(self) -> None:
        conn = self._open_conn()
        try:
            conn.putrequest("POST", "/api/v1/leaderboard")
            conn.putheader("Transfer-Encoding", "chunked")
            conn.putheader("X-Real-IP", self._next_ip())
            conn.endheaders()
            conn.send(b"2\r\n{}\r\n0\r\n\r\n")
            resp = conn.getresponse()
            self.assertEqual(resp.status, 411)
            self.assertEqual(json.loads(resp.read().decode("utf-8")), {"error": "length_required"})
        finally:
            conn.close()

    def test_missing_and_multiple_content_length_headers(self) -> None:
        conn = self._open_conn()
        try:
            conn.putrequest("POST", "/api/v1/leaderboard")
            conn.putheader("X-Real-IP", self._next_ip())
            conn.endheaders()
            resp = conn.getresponse()
            self.assertEqual(resp.status, 411)
            self.assertEqual(json.loads(resp.read().decode("utf-8")), {"error": "length_required"})
        finally:
            conn.close()

        conn2 = self._open_conn()
        try:
            conn2.putrequest("POST", "/api/v1/leaderboard")
            conn2.putheader("Content-Length", "2")
            conn2.putheader("Content-Length", "2")
            conn2.putheader("X-Real-IP", self._next_ip())
            conn2.endheaders()
            conn2.send(b"{}")
            resp2 = conn2.getresponse()
            self.assertEqual(resp2.status, 400)
            self.assertEqual(json.loads(resp2.read().decode("utf-8"))["error"], "bad_request")
        finally:
            conn2.close()

    def test_nan_infinity_depth_over_8_and_duplicate_keys_return_400(self) -> None:
        for bad_raw in (
            b'{"decode_tps": NaN}', b'{"decode_tps": Infinity}', b'{"decode_tps": -Infinity}',
            b"[" * 9 + b"1" + b"]" * 9, b"[" * 4096 + b"]" * 4096, b'{"a": 1, "a": 2}', b"{bad json",
            b'{"client_ts": ' + (b"9" * 5000) + b"}",
        ):
            st, _, raw = self._request("POST", "/api/v1/leaderboard", body=bad_raw, headers={"Content-Type": "application/json"})
            self.assertEqual(st, 400)
            self.assertEqual(json.loads(raw.decode("utf-8"))["error"], "bad_request")

    def test_bool_and_float_as_int_return_422(self) -> None:
        for mut_fn, field in (
            (lambda p: p["hardware"].__setitem__("ram_gb", True), "hardware.ram_gb"),
            (lambda p: p["hardware"].__setitem__("ram_gb", 24.0), "hardware.ram_gb"),
            (lambda p: p["eval"]["gates"][0].__setitem__("passed", True), "eval.gates[0].passed"),
        ):
            p = make_valid_payload()
            mut_fn(p)
            st, _, body = self._post_json(p)
            self.assertEqual(st, 422)
            self.assertEqual(body, {"error": "validation_failed", "reason": "invalid_type", "field": field})

    def test_public_post_rejects_official_ci_with_422(self) -> None:
        for tier in ("official_ci", "verified_audit", "bogus_tier"):
            p = make_valid_payload()
            p["provenance_tier"] = tier
            st, _, body = self._post_json(p)
            self.assertEqual(st, 422)
            self.assertEqual(body, {"error": "validation_failed", "reason": "invalid_provenance_tier", "field": "provenance_tier"})

    def test_unknown_fields_top_and_gates_return_422(self) -> None:
        p1 = make_valid_payload()
        p1["extra_field"] = "surprise"
        st1, _, b1 = self._post_json(p1)
        self.assertEqual(st1, 422)
        self.assertEqual(b1, {"error": "validation_failed", "reason": "unknown_field", "field": "extra_field"})

        p2 = make_valid_payload()
        p2["eval"]["gates"][2]["raw_output"] = "leaked completion"
        st2, _, b2 = self._post_json(p2)
        self.assertEqual(st2, 422)
        self.assertEqual(b2, {"error": "validation_failed", "reason": "unknown_field", "field": "eval.gates[2].raw_output"})

    def test_control_characters_return_422(self) -> None:
        for ctrl in ("\x00", "\n", "\r", "\t", "\x1f"):
            p = make_valid_payload()
            p["model"]["model_name"] = f"Qwen3{ctrl}8B"
            st, _, body = self._post_json(p)
            self.assertEqual(st, 422)
            self.assertEqual(body, {"error": "validation_failed", "reason": "control_character", "field": "model.model_name"})

    def test_pii_denylist_blocks_all_vectors_with_422(self) -> None:
        pii_vectors = [
            "/Users/alice/models/qwen.gguf", "C:\\models\\qwen.gguf", "~/models/qwen.gguf", "alice@example.com",
            "models%2fqwen.gguf", "models%2Fqwen.gguf", "models%5cqwen.gguf", "%7ealice",
            "file:///tmp/model.gguf", "file:model.gguf", "D:model.gguf",
            "stu-studio.local", "mac.lan", "node.internal", "nas.home.arpa",
            "Users", "my_users_dir", "home",
            "::1", "fe80::", "fe80::1%en0", "::ffff:127.0.0.1", "127.0.0.1", "192.168.1.42", "[::1]:8080",
        ]
        for bad_str in pii_vectors:
            p = make_valid_payload()
            p["model"]["model_name"] = bad_str
            st, _, body = self._post_json(p)
            self.assertEqual(st, 422, bad_str)
            self.assertEqual(body, {"error": "validation_failed", "reason": "pii_or_disallowed_token", "field": "model.model_name"})

    def test_eval_and_payload_sha256_mismatch_return_422(self) -> None:
        p_eval = make_valid_payload()
        p_eval["eval"]["eval_sha256"] = "f" * 64
        st1, _, b1 = self._post_json(p_eval)
        self.assertEqual(st1, 422)
        self.assertEqual(b1, {"error": "validation_failed", "reason": "eval_sha256_mismatch", "field": "eval.eval_sha256"})

        p_pay = make_valid_payload()
        p_pay["payload_sha256"] = "a" * 64
        st2, _, b2 = self._post_json(p_pay)
        self.assertEqual(st2, 422)
        self.assertEqual(b2, {"error": "validation_failed", "reason": "payload_sha256_mismatch", "field": "payload_sha256"})

    def test_physics_invalid_ram_gb_returns_422(self) -> None:
        p = make_valid_payload()
        p["hardware"]["ram_gb"] = 20
        st, _, body = self._post_json(resign_payload(p))
        self.assertEqual(st, 422)
        self.assertEqual(body, {"error": "validation_failed", "reason": "implausible_ram_gb", "field": "hardware.ram_gb"})

    def test_physics_decode_tps_over_1500_returns_422(self) -> None:
        p = make_valid_payload()
        p["model"]["file_bytes"] = 100_000_000
        p["model"]["active_bytes"] = 100_000_000
        p["metrics"]["decode_tps"] = 1500.001
        st, _, body = self._post_json(resign_payload(p))
        self.assertEqual(st, 422)
        self.assertEqual(body, {"error": "validation_failed", "reason": "implausible_decode_tps", "field": "metrics.decode_tps"})

    def test_physics_moe_active_bytes_passes_and_over_1_2_tbps_returns_422(self) -> None:
        moe_ok = make_valid_payload()
        moe_ok["model"].update({
            "model_name": "Qwen4-35B-A3B-UD-Q6_K_XL", "model_family": "qwen4", "quant": "UD-Q6_K_XL",
            "file_bytes": 52_210_000_000, "active_bytes": 4_475_142_857,
        })
        moe_ok["metrics"]["decode_tps"] = 67.960
        moe_ok["metrics"]["peak_rss_mb"] = 33730.56
        moe_ok = resign_payload(moe_ok)
        self.assertGreater(moe_ok["metrics"]["decode_tps"] * moe_ok["model"]["file_bytes"], 3.5e12)

        st_ok, _, body_ok = self._post_json(moe_ok)
        self.assertEqual(st_ok, 201)
        self.assertEqual(body_ok["status"], "created")

        moe_bad = copy.deepcopy(moe_ok)
        moe_bad["model"]["active_bytes"] = 20_000_000_000
        st_bad, _, body_bad = self._post_json(resign_payload(moe_bad))
        self.assertEqual(st_bad, 422)
        self.assertEqual(body_bad, {"error": "validation_failed", "reason": "implausible_decode_bandwidth", "field": "metrics.decode_tps"})

    def test_physics_peak_rss_over_125_pct_ram_returns_422(self) -> None:
        p = make_valid_payload()
        p["hardware"]["ram_gb"] = 16
        p["metrics"]["peak_rss_mb"] = 20480.001
        st, _, body = self._post_json(resign_payload(p))
        self.assertEqual(st, 422)
        self.assertEqual(body, {"error": "validation_failed", "reason": "implausible_peak_rss_mb", "field": "metrics.peak_rss_mb"})

    def test_query_sort_sqli_bounds_and_bad_id_hex_return_400(self) -> None:
        for path in (
            "/api/v1/leaderboard?sort=decode_tps;DROP+TABLE+submissions--",
            "/api/v1/leaderboard?order=sideways", "/api/v1/leaderboard?limit=0", "/api/v1/leaderboard?limit=201",
            "/api/v1/leaderboard?offset=-1", "/api/v1/leaderboard?offset=10001", "/api/v1/leaderboard?unknown_param=1",
            "/api/v1/leaderboard/not-valid-hex-id", "/api/v1/leaderboard/ED369968DD603A2A", "/api/v1/leaderboard/ed369968dd603a2",
        ):
            st, _, raw = self._request("GET", path)
            self.assertEqual(st, 400, path)
            self.assertEqual(json.loads(raw.decode("utf-8"))["error"], "bad_request")
        st404, _, _ = self._request("GET", "/api/v1/leaderboard/0123456789abcdef")
        self.assertEqual(st404, 404)

    def test_rate_limit_ipv6_64_fourth_request_429_and_midnight_purge(self) -> None:
        self.assertEqual(lb_server.resolve_client_ip("203.0.113.9", "198.51.100.1"), ipaddress.ip_address("203.0.113.9"))
        p = make_valid_payload()
        for host_suffix in ("1", "2", "abcd:ef01"):
            st, _, _ = self._post_json(p, ip=f"2001:db8:4242:9999::{host_suffix}")
            self.assertIn(st, (200, 201))

        st4, hdrs4, raw4 = self._request(
            "POST", "/api/v1/leaderboard", body=json.dumps(p).encode("utf-8"),
            headers={"Content-Type": "application/json", "X-Real-IP": "2001:db8:4242:9999:ffff:ffff:ffff:ffff", "X-Forwarded-For": "198.51.100.250"},
            auto_ip=False,
        )
        self.assertEqual(st4, 429)
        self.assertEqual(hdrs4.get("retry-after"), "720")
        self.assertEqual(json.loads(raw4.decode("utf-8")), {"error": "rate_limited", "retry_after_s": 720})

        conn = sqlite3.connect(str(self.db_path))
        try:
            rl_rows = conn.execute("SELECT bucket_hash, day FROM rate_limits;").fetchall()
            self.assertGreaterEqual(len(rl_rows), 1)
            for b_hash, _ in rl_rows:
                self.assertNotIn("2001", b_hash)
                self.assertRegex(b_hash, r"^[0-9a-f]{32}$")
            old_day = rl_rows[0][1]
        finally:
            conn.close()

        old_salt = self.db._daily_salt
        self._clock[0] += 86400.0
        st5, _, _ = self._post_json(p, ip="2001:db8:4242:9999::5")
        self.assertEqual(st5, 200)
        self.assertNotEqual(self.db._daily_salt, old_salt)
        conn2 = sqlite3.connect(str(self.db_path))
        try:
            self.assertEqual(conn2.execute("SELECT COUNT(*) FROM rate_limits WHERE day = ?;", (old_day,)).fetchone()[0], 0)
        finally:
            conn2.close()

    def test_exact_dedup_200_and_get_filters_and_detail(self) -> None:
        p = make_valid_payload()
        st1, _, b1 = self._post_json(p)
        self.assertEqual(st1, 201)
        sub_id = b1["id"]

        st2, _, b2 = self._post_json(p)
        self.assertEqual(st2, 200)
        self.assertEqual(b2["status"], "duplicate")
        self.assertEqual(b2["id"], sub_id)

        st_list, _, raw_list = self._request("GET", "/api/v1/leaderboard?chip=M3&eval_verified=1&zero_swap=1&best_only=1&sort=decode_tps&order=desc")
        self.assertEqual(st_list, 200)
        listed = json.loads(raw_list.decode("utf-8"))
        self.assertEqual(listed["meta"]["total"], 1)
        self.assertEqual(listed["items"][0]["id"], sub_id)

        st_det, _, raw_det = self._request("GET", f"/api/v1/leaderboard/{sub_id}")
        self.assertEqual(st_det, 200)
        detail = json.loads(raw_det.decode("utf-8"))
        self.assertEqual(len(detail["eval_proofs"]), 4)
        self.assertEqual(detail["reproduce_cmd"], "rustymetal bench Qwen3-8B-Q4_K_M --ctx-size 8192 --eval")

    def test_sqlite_wal_permissions_and_row_cap(self) -> None:
        self.assertEqual(stat.S_IMODE(os.stat(self.db_dir).st_mode), 0o700)
        self.assertEqual(stat.S_IMODE(os.stat(self.db_path).st_mode), 0o600)
        conn = sqlite3.connect(str(self.db_path))
        try:
            self.assertEqual(conn.execute("PRAGMA journal_mode;").fetchone()[0].lower(), "wal")
        finally:
            conn.close()

        self.db.max_rows = 1
        p1 = make_valid_payload()
        self.assertEqual(self._post_json(p1)[0], 201)
        self.assertEqual(self._post_json(p1)[0], 200)
        p2 = make_valid_payload()
        p2["client_ts"] = 1766400099
        st_cap, _, b_cap = self._post_json(resign_payload(p2))
        self.assertEqual(st_cap, 503)
        self.assertEqual(b_cap["error"], "capacity_exceeded")

    def test_llms_feeds_include_gemma_128k_sparse_kv_benchmark(self) -> None:
        for path in ("/llms.txt", "/llms-full.txt"):
            with self.subTest(path=path):
                status, _, body = self._request("GET", path)
                self.assertEqual(status, 200)
                lines = body.decode("utf-8").splitlines()
                self.assertIn("## Gemma 4 26B-A4B Q4_0 128K sparse sealed KV", lines)
                self.assertIn("- 128K summary sync dropped from 24.97 s to 0.237 s (105x).", lines)
                self.assertIn("## v0.5.4 M3 Ultra 14-model benchmark matrix", lines)
                self.assertTrue(any("3a2544c4" in ln for ln in lines))
                self.assertIn("## v0.5.5 M3 Ultra 14-model benchmark matrix", lines)
                self.assertTrue(any("cd22230b" in ln for ln in lines))

    def test_etag_304_feeds_and_static_web_xss_hygiene(self) -> None:
        self._post_json(make_valid_payload())
        for feed in ("/benchmarks.json", "/llms.txt", "/llms-full.txt"):
            st, hdrs, raw = self._request("GET", feed)
            self.assertEqual(st, 200)
            self.assertEqual(hdrs.get("cache-control"), "max-age=60")
            etag = hdrs.get("etag")
            self.assertIsNotNone(etag)
            self.assertGreater(len(raw), 32)
            st304, _, raw304 = self._request("GET", feed, headers={"If-None-Match": str(etag)})
            self.assertEqual(st304, 304)
            self.assertEqual(raw304, b"")

        for web_path in ("/leaderboard/", "/leaderboard/leaderboard.css", "/leaderboard/leaderboard.js"):
            st_w, hdrs_w, raw_w = self._request("GET", web_path)
            self.assertEqual(st_w, 200)
            self.assertIn("content-security-policy", hdrs_w)
            self.assertGreater(len(raw_w), 64)

        js_src = (HERE / "web" / "leaderboard.js").read_text(encoding="utf-8")
        for sink in ("innerHTML", "outerHTML", "insertAdjacentHTML"):
            self.assertNotIn(sink, js_src)
        html_src = (HERE / "web" / "index.html").read_text(encoding="utf-8")
        self.assertIsNone(re.search(r"<(?:script|link)[^>]+https?://", html_src, re.IGNORECASE))

    def test_sync_history_ingests_real_and_fixture_history_with_zero_pii_leak(self) -> None:
        ci_host = {"chip": "Apple M3 Ultra", "model_id": "Mac15,14", "ram_gb": 96, "macos_version": "15.4", "gpu_cores": 60}
        fixture_rows = [
            {
                "ts": 1797857786, "commit": "0ce7bbcdb8c15fddb91c31dcf5babfd00046022c",
                "commit_subject": "private /Users/alice/secret", "model_key": "Qwen4-35B-A3B-abliterated-UD-Q6_K_XL",
                "model_path": "/Users/alice/models/Qwen4-35B-A3B.gguf", "size_gb": 52.21,
                "llama_version": "build-secret-host.local", "status": "ok", "error": "/Users/alice/should_be_stripped",
                "rustmlx": {"pp512": 1120.5, "tg64": 67.96, "footprint_gb": 32.94, "load_s": 1.2}, "ratio": {"tg64": 1.12},
            },
            {
                "ts": 1797857800, "commit": "0ce7bbcdb8c15fddb91c31dcf5babfd00046022c",
                "model_key": "gpt-oss-20b-MXFP4", "model_path": "/Users/alice/models/gpt-oss-20b.gguf", "size_gb": 12.11,
                "status": "ok", "error": None, "rustmlx": {"pp512": 2400.0, "tg64": 134.19, "footprint_gb": 13.85, "load_s": 0.6},
            },
            {
                "ts": 1797857900, "commit": "0ce7bbcdb8c15fddb91c31dcf5babfd00046022c",
                "model_key": "Broken-Model", "model_path": "/Users/alice/models/broken.gguf", "size_gb": 5.0,
                "status": "rx_error", "error": "panicked at /Users/alice/rustmlx/src/main.rs:42", "rustmlx": {},
            },
        ]
        fixture_path = pathlib.Path(self._tmpdir.name) / "fixture_history.jsonl"
        fixture_path.write_text("\n".join(json.dumps(r) for r in fixture_rows) + "\n", encoding="utf-8")
        summary = sync_history.sync_history_file(fixture_path, ci_host, db=self.db)
        self.assertEqual(summary, {"scanned": 3, "eligible": 2, "inserted": 2, "duplicates": 0, "skipped": 1})

        repo_root = HERE.parent.parent
        candidates = [repo_root / "benchmarks" / "history.jsonl"]
        git_dot = repo_root / ".git"
        if git_dot.is_file():
            gitdir_text = git_dot.read_text(encoding="utf-8").strip()
            if gitdir_text.startswith("gitdir:"):
                gpath = pathlib.Path(gitdir_text.split(":", 1)[1].strip())
                if not gpath.is_absolute():
                    gpath = (repo_root / gpath).resolve()
                candidates.append(gpath.parent.parent.parent / "benchmarks" / "history.jsonl")

        for real_hist in candidates:
            if real_hist.is_file():
                real_summary = sync_history.sync_history_file(real_hist, ci_host, db=self.db)
                self.assertGreater(real_summary["eligible"], 0)
                self.assertEqual(real_summary["inserted"] + real_summary["duplicates"], real_summary["eligible"])
                break

        conn = sqlite3.connect(str(self.db_path))
        try:
            dump_text = "\n".join(conn.iterdump())
            rows = conn.execute("SELECT provenance_tier, eval_total, eval_sha256, model_name FROM submissions;").fetchall()
        finally:
            conn.close()

        self.assertGreaterEqual(len(rows), 2)
        for tier, ev_tot, ev_sha, mname in rows:
            self.assertEqual(tier, "official_ci")
            self.assertEqual(ev_tot, 0)
            self.assertIsNone(ev_sha)
            self.assertFalse(lb_server.has_pii_or_disallowed_token(mname), mname)

        for forbidden in ("/Users/", "alice", "model_path", "should_be_stripped", "build-secret-host"):
            self.assertNotIn(forbidden, dump_text)
        for endpoint in ("/api/v1/leaderboard?limit=200", "/benchmarks.json", "/llms.txt", "/llms-full.txt"):
            st, _, raw = self._request("GET", endpoint)
            self.assertEqual(st, 200)
            txt = raw.decode("utf-8")
            for forbidden in ("/Users/", "alice", "should_be_stripped", "build-secret-host"):
                self.assertNotIn(forbidden, txt)

    def test_permuted_gates_dedup_200_and_unsorted_signature_422(self) -> None:
        p_sorted = make_valid_payload()
        st1, _, b1 = self._post_json(p_sorted)
        self.assertEqual(st1, 201)
        orig_id = b1["id"]

        # Permuted gates carrying canonical sorted payload_sha256 -> exact dedup 200 returning original id.
        p_perm_canon = make_valid_payload()
        p_perm_canon["eval"]["gates"] = [
            p_perm_canon["eval"]["gates"][3],
            p_perm_canon["eval"]["gates"][2],
            p_perm_canon["eval"]["gates"][1],
            p_perm_canon["eval"]["gates"][0],
        ]
        st2, _, b2 = self._post_json(p_perm_canon)
        self.assertEqual(st2, 200)
        self.assertEqual(b2["status"], "duplicate")
        self.assertEqual(b2["id"], orig_id)

        # Permuted gates signed over unsorted gate order -> 422 payload_sha256_mismatch.
        p_unsorted_sig = copy.deepcopy(p_perm_canon)
        fkeys = {"decode_tps", "decode_long_tps", "prefill_tps", "hot_ttft_ms", "peak_rss_mb", "swap_mb", "llama_cpp_ratio"}
        unsorted_doc = {
            k: v for k, v in p_unsorted_sig.items() if k not in ("payload_sha256", "metrics", "eval")
        }
        unsorted_doc["metrics"] = {
            k: (lb_server.CanonFloat(float(v)) if k in fkeys and v is not None else v)
            for k, v in p_unsorted_sig["metrics"].items()
        }
        unsorted_doc["eval"] = {
            **p_unsorted_sig["eval"],
            "gates": [
                {**g, "elapsed_ms": lb_server.CanonFloat(float(g["elapsed_ms"]))}
                for g in p_unsorted_sig["eval"]["gates"]
            ],
        }
        p_unsorted_sig["payload_sha256"] = lb_server.compute_payload_sha256(unsorted_doc)
        self.assertNotEqual(p_unsorted_sig["payload_sha256"], GOLDEN_PAYLOAD_SHA256)

        st3, _, b3 = self._post_json(p_unsorted_sig)
        self.assertEqual(st3, 422)
        self.assertEqual(
            b3,
            {"error": "validation_failed", "reason": "payload_sha256_mismatch", "field": "payload_sha256"},
        )

    def test_integer_upper_bounds_return_422_never_503(self) -> None:
        p_ts = make_valid_payload()
        p_ts["client_ts"] = 1 << 63
        st_ts, _, b_ts = self._post_json(p_ts)
        self.assertEqual(st_ts, 422)
        self.assertEqual(b_ts, {"error": "validation_failed", "reason": "invalid_type", "field": "client_ts"})

        p_ctx = make_valid_payload()
        p_ctx["metrics"]["ctx_len"] = 1 << 31
        st_ctx, _, b_ctx = self._post_json(p_ctx)
        self.assertEqual(st_ctx, 422)
        self.assertEqual(b_ctx, {"error": "validation_failed", "reason": "invalid_type", "field": "metrics.ctx_len"})

        p_huge = make_valid_payload()
        p_huge["model"]["file_bytes"] = 10**400
        p_huge["model"]["active_bytes"] = 10**400
        st_huge, _, b_huge = self._post_json(p_huge)
        self.assertEqual(st_huge, 422)
        self.assertEqual(b_huge, {"error": "validation_failed", "reason": "invalid_type", "field": "model.file_bytes"})

        p_f53 = make_valid_payload()
        p_f53["model"]["file_bytes"] = 1 << 53
        p_f53["model"]["active_bytes"] = 1 << 53
        st_f53, _, b_f53 = self._post_json(p_f53)
        self.assertEqual(st_f53, 422)
        self.assertEqual(b_f53, {"error": "validation_failed", "reason": "invalid_type", "field": "model.file_bytes"})

    def test_non_ascii_content_length_leading_dash_model_and_unprefixed_chip(self) -> None:
        # Non-ASCII digit Content-Length (superscript '²', str.isdigit() == True) -> 400
        conn = self._open_conn()
        try:
            conn.putrequest("POST", "/api/v1/leaderboard")
            conn.putheader("Content-Length", "²")
            conn.putheader("X-Real-IP", self._next_ip())
            conn.endheaders()
            resp = conn.getresponse()
            self.assertEqual(resp.status, 400)
            self.assertEqual(json.loads(resp.read().decode("utf-8"))["error"], "bad_request")
        finally:
            conn.close()

        # Leading '-' model_name rejected -> 422 invalid_type
        p_dash = make_valid_payload()
        p_dash["model"]["model_name"] = "--flag-injection"
        st_dash, _, b_dash = self._post_json(p_dash)
        self.assertEqual(st_dash, 422)
        self.assertEqual(b_dash, {"error": "validation_failed", "reason": "invalid_type", "field": "model.model_name"})

        # Unprefixed "M3 Pro" matched by `?chip=M3`
        p_m3 = make_valid_payload()
        p_m3["hardware"]["chip"] = "M3 Pro"
        p_m3 = resign_payload(p_m3)
        st_ins, _, b_ins = self._post_json(p_m3)
        self.assertEqual(st_ins, 201)

        st_q, _, raw_q = self._request("GET", "/api/v1/leaderboard?chip=M3")
        self.assertEqual(st_q, 200)
        items = json.loads(raw_q.decode("utf-8"))["items"]
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["id"], b_ins["id"])


if __name__ == "__main__":
    unittest.main()
