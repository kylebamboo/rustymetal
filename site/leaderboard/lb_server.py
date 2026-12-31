#!/usr/bin/env python3
"""RustyMetal Apple Silicon Leaderboard HTTP Server (`rustymetal-lb-v1`).

Pure Python 3 stdlib (`http.server.ThreadingHTTPServer` + `sqlite3` WAL); zero external packages.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import hmac
import http.server
import ipaddress
import json
import math
import os
import pathlib
import re
import shlex
import sqlite3
import sys
import threading
import time
import urllib.parse
from typing import Any, Callable

SCHEMA_VERSION = "rustymetal-lb-v1"
EVAL_SUITE_V1 = "eval-v1"
EVAL_PREIMAGE_HEADER = "rustymetal-eval-v1\n"
REQUIRED_GATES = ("code", "math", "niah", "tool_call")

VALID_RAM_GB = frozenset({8, 16, 18, 24, 32, 36, 48, 64, 96, 128, 192, 256, 512})
VALID_TIERS = frozenset({"official_ci", "verified_audit", "community_cli"})
VALID_EXEC_MODES = frozenset({"fast", "exact", "t2"})
VALID_FORMATS = frozenset({"gguf", "safetensors"})

MAX_BODY_BYTES = 16384
MAX_JSON_DEPTH = 8
MAX_DB_ROWS = 100_000
WORKER_SEMAPHORE_LIMIT = 32
SOCKET_TIMEOUT_S = 5.0

MAX_I64 = (1 << 63) - 1
MAX_EXACT_F64_INT = (1 << 53) - 1
MAX_I32 = (1 << 31) - 1

MAX_DECODE_TPS = 1500.0
MAX_DECODE_BW_BPS = 1.2e12
MAX_RSS_OVER_RAM_RATIO = 1.25

RATE_CAPACITY = 3.0
RATE_REFILL_SECONDS = 720.0  # 1 token per 12 minutes

SORT_COLUMNS: dict[str, str] = {
    "decode_tps": "decode_tps",
    "prefill_tps": "prefill_tps",
    "hot_ttft_ms": "hot_ttft_ms",
    "peak_rss_mb": "peak_rss_mb",
    "submitted_at": "submitted_at",
    "llama_cpp_ratio": "llama_cpp_ratio",
    "file_bytes": "file_bytes",
}
ORDER_DIRS: dict[str, str] = {"asc": "ASC", "desc": "DESC"}
ALLOWED_QUERY_KEYS = frozenset({
    "chip", "model", "model_family", "quant", "format", "ram_gb", "ram_min", "ram_max",
    "tier", "provenance_tier", "exec_mode", "eval_verified", "zero_swap", "best_only",
    "sort", "order", "limit", "offset", "q",
})

TOP_LEVEL_KEYS = frozenset({
    "schema_version", "client_ts", "provenance_tier",
    "hardware", "engine", "model", "metrics", "eval", "payload_sha256",
})
HARDWARE_KEYS = frozenset({"chip", "model_id", "ram_gb", "macos_version", "gpu_cores"})
ENGINE_KEYS = frozenset({"rustymetal_version", "git_sha", "exec_mode", "kv_quant", "spec_mode"})
MODEL_KEYS = frozenset({"model_name", "model_family", "quant", "format", "file_bytes", "active_bytes"})
METRICS_KEYS = frozenset({
    "decode_tps", "decode_long_tps", "prefill_tps", "ctx_len",
    "hot_ttft_ms", "peak_rss_mb", "swap_mb", "llama_cpp_ratio",
})
EVAL_KEYS = frozenset({"suite_version", "passed", "total", "eval_sha256", "gates"})
GATE_KEYS = frozenset({"gate_id", "suite_version", "passed", "tokens_generated", "elapsed_ms", "output_sha256"})

SUBMISSION_ID_RE = re.compile(r"^[0-9a-f]{16}$")
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
GIT_SHA_RE = re.compile(r"^(?:unknown|[0-9a-f]{7,40})$")
CHIP_GEN_RE = re.compile(r"^m[1-9]$", re.IGNORECASE)

PII_PCT_ENCODED_RE = re.compile(r"%(?:2f|5c|7e|40|00)", re.IGNORECASE)
PII_DRIVE_OR_SCHEME_RE = re.compile(r"[A-Za-z]:")
PII_LOCAL_DOMAIN_RE = re.compile(r"(?:^|\.)(?:local|lan|internal|home\.arpa)(?:$|[^A-Za-z0-9])", re.IGNORECASE)
PII_HOME_USERS_RE = re.compile(r"(?:^|[^A-Za-z0-9])(?:users|home)(?:$|[^A-Za-z0-9])", re.IGNORECASE)
TOKEN_SPLIT_RE = re.compile(r"[\s,;()]+")

HERE = pathlib.Path(__file__).resolve().parent
DEFAULT_SCHEMA_PATH = HERE / "schema.sql"
DEFAULT_WEB_ROOT = HERE / "web"


class BadRequestError(Exception):
    def __init__(self, detail: str) -> None:
        super().__init__(detail)
        self.detail = detail


class ValidationError(Exception):
    def __init__(self, reason: str, field: str) -> None:
        super().__init__(f"{reason}: {field}")
        self.reason = reason
        self.field = field


class CapacityExceededError(Exception):
    pass


class IdCollisionError(Exception):
    pass


class CanonFloat:
    """Fixed 3-decimal-place IEEE-754 half-to-even canonical float (`-0.000` -> `0.000`)."""

    __slots__ = ("text", "value")

    def __init__(self, raw: float) -> None:
        if not math.isfinite(raw):
            raise ValueError("non-finite float")
        s = f"{raw:.3f}"
        self.text = "0.000" if s == "-0.000" else s
        self.value = float(self.text)


def fmt_f64_3dp(val: float) -> str:
    return CanonFloat(val).text


def canonical_json(node: Any) -> str:
    """Serialize typed values to canonical `rustymetal-lb-v1` UTF-8 JSON matching Rust byte-for-byte."""
    if node is None:
        return "null"
    t = type(node)
    if t is bool:
        return "true" if node else "false"
    if t is int:
        return str(node)
    if isinstance(node, CanonFloat):
        return node.text
    if t is float:
        return CanonFloat(node).text
    if t is str:
        if any(ord(ch) < 0x20 for ch in node):
            raise ValueError("control character in canonical string")
        return json.dumps(node, ensure_ascii=False)
    if t is list or t is tuple:
        return "[" + ",".join(canonical_json(item) for item in node) + "]"
    if t is dict:
        items = sorted(node.items(), key=lambda kv: str(kv[0]).encode("utf-8"))
        return "{" + ",".join(canonical_json(str(k)) + ":" + canonical_json(v) for k, v in items) + "}"
    raise TypeError(f"unsupported canonical JSON type: {t.__name__}")


def compute_eval_sha256(gates: list[dict[str, Any]]) -> str:
    """Compute `eval_sha256` over sorted `code, math, niah, tool_call` records (`elapsed_ms` excluded)."""
    lines = [EVAL_PREIMAGE_HEADER]
    for g in sorted(gates, key=lambda item: str(item["gate_id"])):
        lines.append(
            f"{g['suite_version']}|{g['gate_id']}|{g['passed']}|{g['tokens_generated']}|{g['output_sha256']}\n"
        )
    return hashlib.sha256("".join(lines).encode("utf-8")).hexdigest()


def compute_payload_sha256(canon_payload_without_hash: dict[str, Any]) -> str:
    doc = {k: v for k, v in canon_payload_without_hash.items() if k != "payload_sha256"}
    return hashlib.sha256(canonical_json(doc).encode("utf-8")).hexdigest()


def _is_ip_token(token: str) -> bool:
    cand = token.strip()
    if not cand:
        return False
    if cand.startswith("[") and "]:" in cand:
        host_part, port_part = cand[1:].split("]:", 1)
        if port_part.isdigit():
            cand = host_part
    elif cand.startswith("[") and cand.endswith("]"):
        cand = cand[1:-1]
    elif cand.count(":") == 1 and "." in cand:
        host_part, port_part = cand.rsplit(":", 1)
        if port_part.isdigit():
            cand = host_part
    if ":" in cand and "%" in cand:
        cand = cand.split("%", 1)[0]
    try:
        ipaddress.ip_address(cand)
        return True
    except ValueError:
        return False


def has_pii_or_disallowed_token(value: str) -> bool:
    """Zero-PII denylist check for paths, usernames, schemes, private domains, and IPv4/IPv6 literals."""
    if "/" in value or "\\" in value or "~" in value or "@" in value:
        return True
    if PII_PCT_ENCODED_RE.search(value):
        return True
    unquoted = urllib.parse.unquote(urllib.parse.unquote(value))
    if unquoted != value and ("/" in unquoted or "\\" in unquoted or "~" in unquoted or "@" in unquoted):
        return True
    if PII_DRIVE_OR_SCHEME_RE.search(value) or PII_LOCAL_DOMAIN_RE.search(value) or PII_HOME_USERS_RE.search(value):
        return True
    return _is_ip_token(value) or any(_is_ip_token(tok) for tok in TOKEN_SPLIT_RE.split(value))


def _scan_json_depth_and_parse(raw_bytes: bytes) -> Any:
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise BadRequestError("invalid UTF-8 encoding") from exc

    depth, in_str, esc = 0, False, False
    for ch in text:
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch in ("{", "["):
            depth += 1
            if depth > MAX_JSON_DEPTH:
                raise BadRequestError(f"JSON nesting depth exceeds maximum of {MAX_JSON_DEPTH}")
        elif ch in ("}", "]"):
            depth = max(0, depth - 1)

    def _reject_constant(token: str) -> Any:
        raise BadRequestError(f"non-finite JSON number: {token}")

    def _no_dup_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise BadRequestError(f"duplicate JSON key: {k}")
            out[k] = v
        return out

    try:
        obj = json.loads(text, parse_constant=_reject_constant, object_pairs_hook=_no_dup_pairs)
    except BadRequestError:
        raise
    except (json.JSONDecodeError, RecursionError, ValueError) as exc:
        raise BadRequestError("malformed JSON payload") from exc

    stack: list[tuple[Any, int]] = [(obj, 1 if isinstance(obj, (dict, list)) else 0)]
    while stack:
        cur, d = stack.pop()
        if d > MAX_JSON_DEPTH:
            raise BadRequestError(f"JSON nesting depth exceeds maximum of {MAX_JSON_DEPTH}")
        children = cur.values() if isinstance(cur, dict) else (cur if isinstance(cur, list) else ())
        for val in children:
            if isinstance(val, (dict, list)):
                stack.append((val, d + 1))
    return obj


def _check_dict_keys(obj: Any, allowed: frozenset[str], prefix: str) -> dict[str, Any]:
    if type(obj) is not dict:
        raise ValidationError("invalid_type", prefix or "$")
    for k in obj:
        if type(k) is not str:
            raise ValidationError("invalid_type", prefix or "$")
        field_name = f"{prefix}.{k}" if prefix else k
        if any(ord(c) < 0x20 for c in k):
            raise ValidationError("control_character", field_name)
        if k not in allowed:
            raise ValidationError("unknown_field", field_name)
    for req in allowed:
        if req not in obj:
            raise ValidationError("invalid_type", f"{prefix}.{req}" if prefix else req)
    return obj


def _req_str(val: Any, field: str, *, allow_empty: bool = False, check_pii: bool = True) -> str:
    if type(val) is not str:
        raise ValidationError("invalid_type", field)
    if any(ord(ch) < 0x20 for ch in val):
        raise ValidationError("control_character", field)
    if check_pii and has_pii_or_disallowed_token(val):
        raise ValidationError("pii_or_disallowed_token", field)
    if not allow_empty and not val.strip():
        raise ValidationError("invalid_type", field)
    return val


def _req_int(val: Any, field: str, *, min_val: int | None = None, max_val: int | None = None) -> int:
    if type(val) is not int:
        raise ValidationError("invalid_type", field)
    if (min_val is not None and val < min_val) or (max_val is not None and val > max_val):
        raise ValidationError("invalid_type", field)
    return val


def _req_float(val: Any, field: str, *, nullable: bool = False) -> CanonFloat | None:
    if val is None and nullable:
        return None
    if type(val) not in (int, float):
        raise ValidationError("invalid_type", field)
    fval = float(val)
    if not math.isfinite(fval) or fval < 0.0:
        raise ValidationError("invalid_type", field)
    return CanonFloat(fval)


def validate_and_canonicalize(
    raw_obj: Any, *, allow_official_ci: bool = False
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Validate a decoded JSON submission and return `(canonical_tree, db_record)`."""
    top = _check_dict_keys(raw_obj, TOP_LEVEL_KEYS, "")
    schema_version = _req_str(top["schema_version"], "schema_version")
    if schema_version != SCHEMA_VERSION:
        raise ValidationError("invalid_type", "schema_version")
    client_ts = _req_int(top["client_ts"], "client_ts", min_val=0, max_val=MAX_I64)
    tier = _req_str(top["provenance_tier"], "provenance_tier")
    if (allow_official_ci and tier not in VALID_TIERS) or (not allow_official_ci and tier != "community_cli"):
        raise ValidationError("invalid_provenance_tier", "provenance_tier")
    client_payload_sha = _req_str(top["payload_sha256"], "payload_sha256")

    hw_in = _check_dict_keys(top["hardware"], HARDWARE_KEYS, "hardware")
    chip = _req_str(hw_in["chip"], "hardware.chip")
    model_id = _req_str(hw_in["model_id"], "hardware.model_id")
    ram_gb = _req_int(hw_in["ram_gb"], "hardware.ram_gb")
    macos_version = _req_str(hw_in["macos_version"], "hardware.macos_version")
    gpu_cores = _req_int(hw_in["gpu_cores"], "hardware.gpu_cores", min_val=1, max_val=512)

    eng_in = _check_dict_keys(top["engine"], ENGINE_KEYS, "engine")
    rm_ver = _req_str(eng_in["rustymetal_version"], "engine.rustymetal_version")
    git_sha = _req_str(eng_in["git_sha"], "engine.git_sha")
    if not GIT_SHA_RE.match(git_sha):
        raise ValidationError("invalid_type", "engine.git_sha")
    exec_mode = _req_str(eng_in["exec_mode"], "engine.exec_mode")
    if exec_mode not in VALID_EXEC_MODES:
        raise ValidationError("invalid_type", "engine.exec_mode")
    kv_quant = _req_str(eng_in["kv_quant"], "engine.kv_quant")
    spec_mode = _req_str(eng_in["spec_mode"], "engine.spec_mode")

    mod_in = _check_dict_keys(top["model"], MODEL_KEYS, "model")
    model_name = _req_str(mod_in["model_name"], "model.model_name")
    if model_name.startswith("-"):
        raise ValidationError("invalid_type", "model.model_name")
    model_family = _req_str(mod_in["model_family"], "model.model_family")
    quant = _req_str(mod_in["quant"], "model.quant")
    fmt = _req_str(mod_in["format"], "model.format")
    if fmt not in VALID_FORMATS:
        raise ValidationError("invalid_type", "model.format")
    file_bytes = _req_int(mod_in["file_bytes"], "model.file_bytes", min_val=1, max_val=MAX_EXACT_F64_INT)
    active_bytes = _req_int(mod_in["active_bytes"], "model.active_bytes", min_val=1, max_val=file_bytes)

    met_in = _check_dict_keys(top["metrics"], METRICS_KEYS, "metrics")
    decode_tps = _req_float(met_in["decode_tps"], "metrics.decode_tps")
    decode_long_tps = _req_float(met_in["decode_long_tps"], "metrics.decode_long_tps", nullable=True)
    prefill_tps = _req_float(met_in["prefill_tps"], "metrics.prefill_tps")
    ctx_len = _req_int(met_in["ctx_len"], "metrics.ctx_len", min_val=1, max_val=MAX_I32)
    hot_ttft_ms = _req_float(met_in["hot_ttft_ms"], "metrics.hot_ttft_ms", nullable=True)
    peak_rss_mb = _req_float(met_in["peak_rss_mb"], "metrics.peak_rss_mb")
    swap_mb = _req_float(met_in["swap_mb"], "metrics.swap_mb")
    llama_cpp_ratio = _req_float(met_in["llama_cpp_ratio"], "metrics.llama_cpp_ratio", nullable=True)
    assert decode_tps is not None and prefill_tps is not None and peak_rss_mb is not None and swap_mb is not None

    ev_in = _check_dict_keys(top["eval"], EVAL_KEYS, "eval")
    gates_raw = ev_in["gates"]
    if type(gates_raw) is not list:
        raise ValidationError("invalid_type", "eval.gates")

    canon_gates: list[dict[str, Any]] = []
    for idx, g_raw in enumerate(gates_raw):
        gp = f"eval.gates[{idx}]"
        g_obj = _check_dict_keys(g_raw, GATE_KEYS, gp)
        g_id = _req_str(g_obj["gate_id"], f"{gp}.gate_id")
        g_suite = _req_str(g_obj["suite_version"], f"{gp}.suite_version")
        g_passed = _req_int(g_obj["passed"], f"{gp}.passed", min_val=0, max_val=1)
        g_tokens = _req_int(g_obj["tokens_generated"], f"{gp}.tokens_generated", min_val=0, max_val=0xFFFFFFFF)
        g_elapsed = _req_float(g_obj["elapsed_ms"], f"{gp}.elapsed_ms")
        g_out_sha = _req_str(g_obj["output_sha256"], f"{gp}.output_sha256")
        assert g_elapsed is not None
        if g_id not in REQUIRED_GATES:
            raise ValidationError("invalid_type", f"{gp}.gate_id")
        if g_suite != EVAL_SUITE_V1:
            raise ValidationError("invalid_type", f"{gp}.suite_version")
        if not HEX64_RE.match(g_out_sha):
            raise ValidationError("invalid_type", f"{gp}.output_sha256")
        canon_gates.append({
            "elapsed_ms": g_elapsed, "gate_id": g_id, "output_sha256": g_out_sha,
            "passed": g_passed, "suite_version": g_suite, "tokens_generated": g_tokens,
        })

    if tier == "official_ci" and ev_in["total"] == 0:
        eval_total = _req_int(ev_in["total"], "eval.total", min_val=0, max_val=0)
        eval_passed = _req_int(ev_in["passed"], "eval.passed", min_val=0, max_val=0)
        suite_ver = None if ev_in["suite_version"] is None else _req_str(ev_in["suite_version"], "eval.suite_version")
        if ev_in["eval_sha256"] is not None or len(canon_gates) != 0:
            raise ValidationError("invalid_type", "eval.eval_sha256")
        client_eval_sha: str | None = None
    else:
        suite_ver = _req_str(ev_in["suite_version"], "eval.suite_version")
        if suite_ver != EVAL_SUITE_V1:
            raise ValidationError("invalid_type", "eval.suite_version")
        eval_total = _req_int(ev_in["total"], "eval.total", min_val=4, max_val=4)
        eval_passed = _req_int(ev_in["passed"], "eval.passed", min_val=0, max_val=4)
        client_eval_sha = _req_str(ev_in["eval_sha256"], "eval.eval_sha256")
        if len(canon_gates) != 4 or tuple(sorted(g["gate_id"] for g in canon_gates)) != REQUIRED_GATES:
            raise ValidationError("invalid_type", "eval.gates")
        if sum(int(g["passed"]) for g in canon_gates) != eval_passed:
            raise ValidationError("invalid_type", "eval.passed")

    if ram_gb not in VALID_RAM_GB:
        raise ValidationError("implausible_ram_gb", "hardware.ram_gb")
    if decode_tps.value > MAX_DECODE_TPS:
        raise ValidationError("implausible_decode_tps", "metrics.decode_tps")
    if decode_tps.value * float(active_bytes) > MAX_DECODE_BW_BPS:
        raise ValidationError("implausible_decode_bandwidth", "metrics.decode_tps")
    if decode_long_tps is not None:
        if decode_long_tps.value > MAX_DECODE_TPS:
            raise ValidationError("implausible_decode_tps", "metrics.decode_long_tps")
        if decode_long_tps.value * float(active_bytes) > MAX_DECODE_BW_BPS:
            raise ValidationError("implausible_decode_bandwidth", "metrics.decode_long_tps")
    if peak_rss_mb.value > float(ram_gb) * 1024.0 * MAX_RSS_OVER_RAM_RATIO:
        raise ValidationError("implausible_peak_rss_mb", "metrics.peak_rss_mb")

    if client_eval_sha is not None and client_eval_sha != compute_eval_sha256(canon_gates):
        raise ValidationError("eval_sha256_mismatch", "eval.eval_sha256")

    canon_gates.sort(key=lambda g: str(g["gate_id"]))
    canon_tree: dict[str, Any] = {
        "client_ts": client_ts,
        "engine": {"exec_mode": exec_mode, "git_sha": git_sha, "kv_quant": kv_quant, "rustymetal_version": rm_ver, "spec_mode": spec_mode},
        "eval": {"eval_sha256": client_eval_sha, "gates": canon_gates, "passed": eval_passed, "suite_version": suite_ver, "total": eval_total},
        "hardware": {"chip": chip, "gpu_cores": gpu_cores, "macos_version": macos_version, "model_id": model_id, "ram_gb": ram_gb},
        "metrics": {
            "ctx_len": ctx_len, "decode_long_tps": decode_long_tps, "decode_tps": decode_tps, "hot_ttft_ms": hot_ttft_ms,
            "llama_cpp_ratio": llama_cpp_ratio, "peak_rss_mb": peak_rss_mb, "prefill_tps": prefill_tps, "swap_mb": swap_mb,
        },
        "model": {"active_bytes": active_bytes, "file_bytes": file_bytes, "format": fmt, "model_family": model_family, "model_name": model_name, "quant": quant},
        "provenance_tier": tier,
        "schema_version": schema_version,
    }
    expected_payload_sha = compute_payload_sha256(canon_tree)
    if client_payload_sha != expected_payload_sha:
        raise ValidationError("payload_sha256_mismatch", "payload_sha256")

    dedup_key = "|".join([chip, str(ram_gb), git_sha, exec_mode, kv_quant, spec_mode, model_name, quant, fmt, str(ctx_len)])
    db_record: dict[str, Any] = {
        "id": expected_payload_sha[:16], "schema_version": schema_version, "client_ts": client_ts,
        "provenance_tier": tier, "dedup_key": dedup_key, "chip": chip, "model_id": model_id,
        "ram_gb": ram_gb, "macos_version": macos_version, "gpu_cores": gpu_cores,
        "rustymetal_version": rm_ver, "git_sha": git_sha, "exec_mode": exec_mode,
        "kv_quant": kv_quant, "spec_mode": spec_mode, "model_name": model_name,
        "model_family": model_family, "quant": quant, "format": fmt,
        "file_bytes": file_bytes, "active_bytes": active_bytes,
        "decode_tps": decode_tps.value,
        "decode_long_tps": decode_long_tps.value if decode_long_tps is not None else None,
        "prefill_tps": prefill_tps.value, "ctx_len": ctx_len,
        "hot_ttft_ms": hot_ttft_ms.value if hot_ttft_ms is not None else None,
        "peak_rss_mb": peak_rss_mb.value, "swap_mb": swap_mb.value,
        "llama_cpp_ratio": llama_cpp_ratio.value if llama_cpp_ratio is not None else None,
        "eval_suite_version": suite_ver, "eval_passed": eval_passed, "eval_total": eval_total,
        "eval_sha256": client_eval_sha, "payload_sha256": expected_payload_sha,
        "gates": [
            {
                "gate_id": g["gate_id"], "suite_version": g["suite_version"], "passed": g["passed"],
                "tokens_generated": g["tokens_generated"], "elapsed_ms": g["elapsed_ms"].value,
                "output_sha256": g["output_sha256"],
            }
            for g in canon_gates
        ],
    }
    return canon_tree, db_record


def resolve_client_ip(socket_ip: str, x_real_ip: str | None) -> ipaddress.IPv4Address | ipaddress.IPv6Address:
    """Trust `X-Real-IP` ONLY when the immediate peer socket is loopback (`X-Forwarded-For` ignored)."""
    peer = ipaddress.ip_address(socket_ip.split("%", 1)[0])
    if isinstance(peer, ipaddress.IPv6Address) and peer.ipv4_mapped is not None:
        peer = peer.ipv4_mapped
    if peer.is_loopback and x_real_ip:
        try:
            parsed = ipaddress.ip_address(x_real_ip.strip().split("%", 1)[0])
            if isinstance(parsed, ipaddress.IPv6Address) and parsed.ipv4_mapped is not None:
                return parsed.ipv4_mapped
            return parsed
        except ValueError:
            return peer
    return peer


def ip_rate_bucket_key(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> str:
    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
        ip_obj = ip_obj.ipv4_mapped
    if isinstance(ip_obj, ipaddress.IPv4Address):
        return f"v4:{ip_obj.compressed}"
    return f"v6:{ipaddress.IPv6Network((ip_obj, 64), strict=False).network_address.compressed}/64"


def build_reproduce_cmd(row: dict[str, Any]) -> str:
    parts = ["rustymetal", "bench", shlex.quote(str(row["model_name"])), "--ctx-size", str(int(row["ctx_len"]))]
    if row.get("exec_mode") == "exact":
        parts.append("--exact")
    elif row.get("exec_mode") == "t2":
        parts.append("--t2")
    parts.append("--eval")
    return " ".join(parts)


class LeaderboardDB:
    """Thread-safe SQLite WAL storage + RAM-only daily HMAC rate limiter."""

    def __init__(
        self,
        db_path: str | pathlib.Path,
        *,
        schema_path: pathlib.Path = DEFAULT_SCHEMA_PATH,
        max_rows: int = MAX_DB_ROWS,
        now_fn: Callable[[], float] = time.time,
    ) -> None:
        self.db_path = pathlib.Path(db_path)
        self.schema_path = schema_path
        self.max_rows = max_rows
        self._now_fn = now_fn
        self._write_lock = threading.Lock()
        self._daily_salt = os.urandom(32)
        self._salt_day = self._utc_day(self._now_fn())
        self._init_filesystem_and_schema()

    @staticmethod
    def _utc_day(ts: float) -> str:
        return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d")

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=5.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA synchronous = NORMAL;")
        conn.execute("PRAGMA busy_timeout = 5000;")
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _enforce_permissions(self) -> None:
        db_dir = self.db_path.parent
        db_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(db_dir, 0o700)
        for suffix in ("", "-wal", "-shm"):
            p = pathlib.Path(str(self.db_path) + suffix)
            if p.exists():
                os.chmod(p, 0o600)

    def _init_filesystem_and_schema(self) -> None:
        self._enforce_permissions()
        schema_sql = self.schema_path.read_text(encoding="utf-8")
        with self._write_lock:
            conn = self._connect()
            try:
                conn.executescript(schema_sql)
            finally:
                conn.close()
            self._enforce_permissions()

    def check_rate_limit(self, ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> int | None:
        bucket_key = ip_rate_bucket_key(ip_obj)
        with self._write_lock:
            now_ts = self._now_fn()
            today = self._utc_day(now_ts)
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE;")
                if today != self._salt_day:
                    self._daily_salt = os.urandom(32)
                    self._salt_day = today
                    conn.execute("DELETE FROM rate_limits WHERE day != ?;", (today,))
                bucket_hash = hmac.new(self._daily_salt, bucket_key.encode("utf-8"), hashlib.sha256).hexdigest()[:32]
                row = conn.execute(
                    "SELECT tokens, updated_at FROM rate_limits WHERE bucket_hash = ? AND day = ?;",
                    (bucket_hash, today),
                ).fetchone()
                avail = (
                    RATE_CAPACITY if row is None
                    else min(RATE_CAPACITY, float(row["tokens"]) + max(0.0, now_ts - float(row["updated_at"])) / RATE_REFILL_SECONDS)
                )
                if avail < 1.0:
                    conn.execute("COMMIT;")
                    return max(1, int(math.ceil((1.0 - avail) * RATE_REFILL_SECONDS)))
                conn.execute(
                    "INSERT INTO rate_limits (bucket_hash, day, tokens, updated_at) VALUES (?, ?, ?, ?) "
                    "ON CONFLICT(bucket_hash) DO UPDATE SET day = excluded.day, tokens = excluded.tokens, updated_at = excluded.updated_at;",
                    (bucket_hash, today, avail - 1.0, now_ts),
                )
                conn.execute("COMMIT;")
                return None
            except Exception:
                try:
                    conn.execute("ROLLBACK;")
                except sqlite3.Error:
                    pass
                raise
            finally:
                conn.close()

    def insert_submission(self, rec: dict[str, Any], *, submitted_at: int | None = None) -> tuple[bool, str]:
        with self._write_lock:
            now_int = submitted_at if submitted_at is not None else int(self._now_fn())
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE;")
                existing = conn.execute("SELECT id FROM submissions WHERE payload_sha256 = ?;", (rec["payload_sha256"],)).fetchone()
                if existing is not None:
                    conn.execute("COMMIT;")
                    return False, str(existing["id"])
                if int(conn.execute("SELECT COUNT(*) AS n FROM submissions;").fetchone()["n"]) >= self.max_rows:
                    conn.execute("ROLLBACK;")
                    raise CapacityExceededError(f"row cap of {self.max_rows} reached")
                sub_id = rec["id"]
                if conn.execute("SELECT 1 FROM submissions WHERE id = ?;", (sub_id,)).fetchone() is not None:
                    conn.execute("ROLLBACK;")
                    raise IdCollisionError("submission id prefix collision")
                conn.execute(
                    "INSERT INTO submissions ("
                    "id, schema_version, submitted_at, client_ts, provenance_tier, dedup_key, "
                    "chip, model_id, ram_gb, macos_version, gpu_cores, "
                    "rustymetal_version, git_sha, exec_mode, kv_quant, spec_mode, "
                    "model_name, model_family, quant, format, file_bytes, active_bytes, "
                    "decode_tps, decode_long_tps, prefill_tps, ctx_len, hot_ttft_ms, "
                    "peak_rss_mb, swap_mb, llama_cpp_ratio, "
                    "eval_suite_version, eval_passed, eval_total, eval_sha256, payload_sha256, hidden"
                    ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0);",
                    (
                        sub_id, rec["schema_version"], now_int, rec["client_ts"], rec["provenance_tier"], rec["dedup_key"],
                        rec["chip"], rec["model_id"], rec["ram_gb"], rec["macos_version"], rec["gpu_cores"],
                        rec["rustymetal_version"], rec["git_sha"], rec["exec_mode"], rec["kv_quant"], rec["spec_mode"],
                        rec["model_name"], rec["model_family"], rec["quant"], rec["format"], rec["file_bytes"], rec["active_bytes"],
                        rec["decode_tps"], rec["decode_long_tps"], rec["prefill_tps"], rec["ctx_len"], rec["hot_ttft_ms"],
                        rec["peak_rss_mb"], rec["swap_mb"], rec["llama_cpp_ratio"],
                        rec["eval_suite_version"], rec["eval_passed"], rec["eval_total"], rec["eval_sha256"], rec["payload_sha256"],
                    ),
                )
                for g in rec["gates"]:
                    conn.execute(
                        "INSERT INTO eval_proofs (submission_id, gate_id, suite_version, passed, tokens_generated, elapsed_ms, output_sha256) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?);",
                        (sub_id, g["gate_id"], g["suite_version"], g["passed"], g["tokens_generated"], g["elapsed_ms"], g["output_sha256"]),
                    )
                conn.execute("COMMIT;")
                self._enforce_permissions()
                return True, sub_id
            except Exception:
                try:
                    conn.execute("ROLLBACK;")
                except sqlite3.Error:
                    pass
                raise
            finally:
                conn.close()

    def query_leaderboard(self, params: dict[str, str]) -> dict[str, Any]:
        for k in params:
            if k not in ALLOWED_QUERY_KEYS:
                raise BadRequestError(f"unknown query parameter: {k}")
        sort_key = params.get("sort", "decode_tps")
        if sort_key not in SORT_COLUMNS:
            raise BadRequestError("invalid sort column")
        sort_col = SORT_COLUMNS[sort_key]
        order_key = params.get("order", "desc").lower()
        if order_key not in ORDER_DIRS:
            raise BadRequestError("invalid sort order")
        order_dir = ORDER_DIRS[order_key]

        limit = _parse_query_int(params.get("limit"), "limit", default=50, min_v=1, max_v=200)
        offset = _parse_query_int(params.get("offset"), "offset", default=0, min_v=0, max_v=10000)
        best_only = _parse_query_flag(params.get("best_only"), "best_only", default=0)
        view_name = "v_best_per_chip_model" if best_only == 1 else "v_leaderboard_public"

        where: list[str] = []
        binds: list[Any] = []
        if params.get("chip"):
            c_val = params["chip"].strip()
            if CHIP_GEN_RE.match(c_val):
                cl = c_val.lower()
                where.append("(LOWER(chip) = ? OR LOWER(chip) LIKE ? OR LOWER(chip) LIKE ? OR LOWER(chip) LIKE ?)")
                binds.extend([cl, f"{cl} %", f"% {cl}", f"% {cl} %"])
            else:
                where.append("LOWER(chip) = LOWER(?)")
                binds.append(c_val)
        for q_param, col_name in (
            ("model", "model_name"), ("model_family", "model_family"),
            ("quant", "quant"), ("format", "format"), ("exec_mode", "exec_mode"),
        ):
            if params.get(q_param):
                where.append(f"LOWER({col_name}) = LOWER(?)")
                binds.append(params[q_param].strip())

        tier_val = params.get("tier") or params.get("provenance_tier")
        if tier_val:
            if tier_val not in VALID_TIERS:
                raise BadRequestError("invalid provenance tier filter")
            where.append("provenance_tier = ?")
            binds.append(tier_val)

        for r_key, op, min_r in (("ram_gb", "=", 1), ("ram_min", ">=", 0), ("ram_max", "<=", 0)):
            if params.get(r_key, "") != "":
                where.append(f"ram_gb {op} ?")
                binds.append(_parse_query_int(params[r_key], r_key, default=0, min_v=min_r, max_v=4096))

        for f_key in ("eval_verified", "zero_swap"):
            if params.get(f_key, "") != "":
                where.append(f"{f_key} = ?")
                binds.append(_parse_query_flag(params[f_key], f_key, default=0))

        if params.get("q"):
            esc = params["q"].strip().lower().replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            where.append("(LOWER(model_name) LIKE ? ESCAPE '\\' OR LOWER(chip) LIKE ? ESCAPE '\\')")
            binds.extend([f"%{esc}%", f"%{esc}%"])

        where_sql = ("WHERE " + " AND ".join(where)) if where else ""
        order_sql = f"ORDER BY CASE WHEN {sort_col} IS NULL THEN 1 ELSE 0 END ASC, {sort_col} {order_dir}, id ASC"

        conn = self._connect()
        try:
            total = int(conn.execute(f"SELECT COUNT(*) AS n FROM {view_name} {where_sql};", binds).fetchone()["n"])
            items = [
                dict(r)
                for r in conn.execute(f"SELECT * FROM {view_name} {where_sql} {order_sql} LIMIT ? OFFSET ?;", [*binds, limit, offset]).fetchall()
            ]
            kpi_row = conn.execute(
                "SELECT COUNT(*) AS total_submissions, COALESCE(SUM(eval_verified), 0) AS eval_verified_submissions, "
                "COUNT(DISTINCT chip) AS distinct_chips, COUNT(DISTINCT model_name) AS distinct_models, "
                "MAX(decode_tps) AS peak_decode_tps, MAX(prefill_tps) AS peak_prefill_tps, MAX(llama_cpp_ratio) AS peak_llama_cpp_ratio, "
                "CASE WHEN COUNT(*) > 0 THEN ROUND(100.0 * SUM(zero_swap) / COUNT(*), 1) ELSE 100.0 END AS zero_swap_pct "
                "FROM v_leaderboard_public;"
            ).fetchone()
            chips = [str(r["chip"]) for r in conn.execute("SELECT DISTINCT chip FROM v_leaderboard_public ORDER BY chip ASC;").fetchall()]
            models = [str(r["model_name"]) for r in conn.execute("SELECT DISTINCT model_name FROM v_leaderboard_public ORDER BY model_name ASC;").fetchall()]
            ram_tiers = [int(r["ram_gb"]) for r in conn.execute("SELECT DISTINCT ram_gb FROM v_leaderboard_public ORDER BY ram_gb ASC;").fetchall()]
        finally:
            conn.close()

        return {
            "schema_version": SCHEMA_VERSION,
            "items": items,
            "meta": {
                "total": total, "limit": limit, "offset": offset, "sort": sort_key, "order": order_key,
                "best_only": best_only,
                "filters": {"chips": chips, "models": models, "ram_tiers": ram_tiers},
                "kpis": dict(kpi_row) if kpi_row is not None else {},
            },
        }

    def get_submission_detail(self, sub_id: str) -> dict[str, Any] | None:
        if not SUBMISSION_ID_RE.match(sub_id):
            raise BadRequestError("submission id must be 16 lowercase hex characters")
        conn = self._connect()
        try:
            row = conn.execute("SELECT * FROM v_leaderboard_public WHERE id = ?;", (sub_id,)).fetchone()
            if row is None:
                return None
            proofs = conn.execute(
                "SELECT gate_id, suite_version, passed, tokens_generated, elapsed_ms, output_sha256 "
                "FROM eval_proofs WHERE submission_id = ? ORDER BY gate_id ASC;",
                (sub_id,),
            ).fetchall()
        finally:
            conn.close()
        out = dict(row)
        out["eval_proofs"] = [dict(p) for p in proofs]
        out["reproduce_cmd"] = build_reproduce_cmd(out)
        return out

    def export_best_rows(self) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        conn = self._connect()
        try:
            kpi = dict(conn.execute(
                "SELECT COUNT(*) AS total_submissions, COALESCE(SUM(eval_verified), 0) AS eval_verified_submissions, "
                "COUNT(DISTINCT chip) AS distinct_chips, COUNT(DISTINCT model_name) AS distinct_models, "
                "MAX(decode_tps) AS peak_decode_tps, MAX(prefill_tps) AS peak_prefill_tps, MAX(llama_cpp_ratio) AS peak_llama_cpp_ratio "
                "FROM v_leaderboard_public;"
            ).fetchone())
            rows = [
                dict(r)
                for r in conn.execute("SELECT * FROM v_best_per_chip_model ORDER BY eval_verified DESC, decode_tps DESC, id ASC LIMIT 200;").fetchall()
            ]
        finally:
            conn.close()
        return kpi, rows


def _parse_query_int(raw: str | None, name: str, *, default: int, min_v: int, max_v: int) -> int:
    if raw is None or raw == "":
        return default
    if not re.match(r"^-?\d+$", raw.strip()):
        raise BadRequestError(f"{name} must be an integer in {min_v}..={max_v}")
    val = int(raw.strip())
    if val < min_v or val > max_v:
        raise BadRequestError(f"{name} must be an integer in {min_v}..={max_v}")
    return val


def _parse_query_flag(raw: str | None, name: str, *, default: int) -> int:
    if raw is None or raw == "":
        return default
    if raw not in ("0", "1"):
        raise BadRequestError(f"{name} must be 0 or 1")
    return int(raw)


def render_benchmarks_json(db: LeaderboardDB) -> bytes:
    kpi, rows = db.export_best_rows()
    doc = {"schema_version": SCHEMA_VERSION, "summary": kpi, "best_per_chip_model": rows}
    return json.dumps(doc, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


GEMMA_Q4_0_BENCHMARK = (
    "## Gemma 4 26B-A4B Q4_0 mapped weights",
    "- RustyMetal main (`fef125dc`) vs the previous repacked path (`241d4415`) on an M3 Ultra with 96 GB.",
    "- Allocator-tracked peak memory dropped from 28.47 GB to 15.29 GB (46.3%). Model load went from 2.03 s to 1.45 s.",
    "- At 64 tokens of context, decode held at about 115.5 tok/s. This paired Fast-mode run used the text checkpoint.",
    "- Method and memory accounting: https://github.com/kylebamboo/rustymetal/blob/main/docs/MAPPED_WEIGHTS.md#gemma-4-26b-a4b-q4_0",
    "",
)

GEMMA_128K_SPARSE_KV_BENCHMARK = (
    "## Gemma 4 26B-A4B Q4_0 128K sparse sealed KV",
    "- RustyMetal main (`12f6cd40`) Slice 3 GPU `sub16` router (`delta = off`) with single-pass GPU summary sync and cached block moments.",
    "- 128K summary sync dropped from 24.97 s to 0.237 s (105x).",
    "- Decode tail at 128K (`k=32`): mean KL dropped from 0.9445 to 0.3742 (-60%), max KL from 7.959 to 1.952 (-75%), >1 nat from 18/63 to 6/63 at 71.8 tok/s (within 0.46 ms/tok of legacy SimHash).",
    "- At `k=64`: mean KL 0.3524, max KL 1.746, 90.5% argmax agreement (matches Dense TQ4) at 63.4 tok/s.",
    "- Method and kernel notes: https://github.com/kylebamboo/rustymetal/blob/main/docs/PERFORMANCE_NOTES.md#dyadic-sparse-sealed-kv-slice-3-128k-gemma-4-december-2026",
    "",
)

V054_FULL_BENCHMARK = (
    "## v0.5.4 M3 Ultra 14-model benchmark matrix",
    "- RustyMetal v0.5.4 (`3a2544c4`) vs `llama-bench b13368` across all 14 local decoder GGUFs on Apple M3 Ultra (96 GB).",
    "- 6/14 models >=1.00x `tg64` (11/14 >=0.90x) and 8/14 >=1.00x `pp4096` (13/14 >=0.90x), with zero regressions >2.7% vs v0.5.3 (`0c73d989`).",
    "- Highlights: `gemma-4-26B-A4B-it-Q4_0` +6.5% `pp4096` (1920.3 tok/s, 1.05x llama.cpp, 4.0 GB footprint, 4.69 s load); `Qwen3-8B-NVFP4` 97.3 tok/s (1.15x, +2.1%); `Qwen3-8B-Q5_K_M` 84.2 tok/s (1.12x, +2.2%); `Qwen3-8B-Q4_K_M` 91.1 tok/s (+2.7%); `GLM-4.7-Flash-UD-Q4_K_XL` 1.18x `pp4096` and 1.17x `tg8192` (5.4 GB footprint); `AitherBits-4B-v2-Qwen35-PTQ1_0` 119.9 tok/s (16.14x, +3.3%).",
    "",
)

V055_FULL_BENCHMARK = (
    "## v0.5.5 M3 Ultra 14-model benchmark matrix",
    "- RustyMetal v0.5.5 (`cd22230b`) vs `llama-bench b13368` across the same 14 local decoder GGUFs on Apple M3 Ultra (96 GB; 14/14 ok, 0 `rx_error`).",
    "- 6/14 models >=1.00x `tg64` (12/14 >=0.90x) and 7/14 >=1.00x `pp4096` (14/14 >=0.90x), with zero regressions >3.3% vs v0.5.4 (`3a2544c4`; range -3.29% to +2.40%).",
    "- Highlights: `AitherBits-4B-v2-Qwen35-PTQ1_0` 118.7 tok/s `tg64` (15.98x), 110.0 tok/s `tg8192` (15.80x), 1858.0 tok/s `pp4096` (4.73x); `qwen3.5-0.8b-q1_0` 359.5 tok/s `tg64` (1.22x); `GLM-4.7-Flash-UD-Q4_K_XL` 1.18x `pp4096` (1209.2 tok/s) and 1.18x `tg8192` (63.9 tok/s, 5.4 GB footprint); `Qwen3-8B-NVFP4` 95.7 tok/s (1.13x); `Qwen3-8B-Q5_K_M` 82.8 tok/s (1.10x, 1.05x `pp4096`); `gemma-4-26B-A4B-it-Q4_0` 1909.4 tok/s `pp4096` (1.05x, 4.0 GB footprint, +1.1% `tg64`, +1.3% `tg8192`); `LFM2-8B-A1B-Q4_K_M` 4357.8 tok/s `pp4096` (1.04x, +2.4% `pp512`, +1.9% `tg64`).",
    "",
)


def render_llms_txt(db: LeaderboardDB) -> bytes:
    kpi, rows = db.export_best_rows()
    lines = [
        "# RustyMetal — Zero-Dependency Bit-Exact Apple Silicon LLM Engine",
        "",
        "> Zero external Cargo crates. 0-ULP GPU == CPU reference contract (`ExecMode::Exact` / `T2`).",
        "> Live Apple Silicon benchmark telemetry verified via `rustymetal-lb-v1`.",
        "",
        "## Machine-Readable Feeds",
        "- Full benchmark JSON: /benchmarks.json",
        "- Extended telemetry & schema reference: /llms-full.txt",
        "- Leaderboard REST API: /api/v1/leaderboard",
        "",
        *V055_FULL_BENCHMARK,
        *V054_FULL_BENCHMARK,
        *GEMMA_Q4_0_BENCHMARK,
        *GEMMA_128K_SPARSE_KV_BENCHMARK,
        "## Fleet Summary",
        f"- Total verified & CI runs: {kpi.get('total_submissions', 0)}",
        f"- Eval-verified (4/4 Exact gates) runs: {kpi.get('eval_verified_submissions', 0)}",
        f"- Distinct Apple Silicon chips: {kpi.get('distinct_chips', 0)}",
        f"- Distinct models: {kpi.get('distinct_models', 0)}",
        f"- Peak decode throughput: {kpi.get('peak_decode_tps') or 0:.2f} tok/s",
        f"- Peak prefill throughput: {kpi.get('peak_prefill_tps') or 0:.2f} tok/s",
        "",
        "## Top Best-Per-Chip/Model Runs",
    ]
    for r in rows[:25]:
        badge = "eval-4/4" if r["eval_verified"] else r["provenance_tier"]
        ratio = f", {r['llama_cpp_ratio']:.2f}x vs llama.cpp" if r["llama_cpp_ratio"] else ""
        lines.append(
            f"- {r['chip']} ({r['ram_gb']} GB) | {r['model_name']} [{r['quant']}] | "
            f"decode {r['decode_tps']:.2f} tok/s, prefill {r['prefill_tps']:.2f} tok/s{ratio} ({badge})"
        )
    lines.append("")
    return "\n".join(lines).encode("utf-8")


def render_llms_full_txt(db: LeaderboardDB) -> bytes:
    kpi, rows = db.export_best_rows()
    lines = [
        "# RustyMetal — Full Apple Silicon Benchmark Telemetry & `rustymetal-lb-v1` Reference",
        "",
        "## Verification & Privacy Contract",
        "- Schema: `rustymetal-lb-v1` canonical UTF-8 JSON (3dp IEEE-754 half-to-even floats, sorted keys).",
        "- Determinism: `eval-v1` runs 4 greedy Exact-mode gates (`code`, `math`, `niah`, `tool_call`).",
        "- Zero-PII: bare model slugs only; paths, usernames, hostnames, and IP literals are rejected.",
        "- Physics bounds: Apple Silicon RAM tiers, `decode_tps <= 1500`, `decode_tps * active_bytes <= 1.2 TB/s`.",
        "",
        *V055_FULL_BENCHMARK,
        *V054_FULL_BENCHMARK,
        *GEMMA_Q4_0_BENCHMARK,
        *GEMMA_128K_SPARSE_KV_BENCHMARK,
        f"## Best-Per-Chip/Model Matrix ({len(rows)} entries, {kpi.get('total_submissions', 0)} total runs)",
        "",
        "| ID | Chip | RAM | Model | Quant | Mode | Decode (tok/s) | Prefill (tok/s) | Footprint (MB) | vs llama.cpp | Tier | Eval |",
        "|---|---|---:|---|---|---|---:|---:|---:|---:|---|---|",
    ]
    for r in rows:
        ratio_s = f"{r['llama_cpp_ratio']:.3f}x" if r["llama_cpp_ratio"] is not None else "-"
        eval_s = f"{r['eval_passed']}/{r['eval_total']}" if r["eval_total"] else "-"
        lines.append(
            f"| {r['id']} | {r['chip']} | {r['ram_gb']} GB | {r['model_name']} | {r['quant']} | "
            f"{r['exec_mode']} | {r['decode_tps']:.3f} | {r['prefill_tps']:.3f} | "
            f"{r['peak_rss_mb']:.1f} | {ratio_s} | {r['provenance_tier']} | {eval_s} |"
        )
    lines.append("")
    return "\n".join(lines).encode("utf-8")


def _etag_matches(if_none_match: str | None, etag: str) -> bool:
    if not if_none_match:
        return False
    for raw_tok in if_none_match.split(","):
        tok = raw_tok.strip()
        if tok == "*" or (tok[2:].strip() if tok.startswith("W/") else tok) == etag:
            return True
    return False


class LeaderboardHTTPServer(http.server.ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        db: LeaderboardDB,
        *,
        web_root: pathlib.Path = DEFAULT_WEB_ROOT,
        max_workers: int = WORKER_SEMAPHORE_LIMIT,
    ) -> None:
        self.db = db
        self.web_root = web_root
        self._worker_sem = threading.Semaphore(max_workers)
        super().__init__(server_address, LeaderboardRequestHandler)

    def process_request(self, request: Any, client_address: Any) -> None:
        if not self._worker_sem.acquire(timeout=SOCKET_TIMEOUT_S):
            self.shutdown_request(request)
            return
        try:
            threading.Thread(target=self._process_guarded, args=(request, client_address), daemon=True).start()
        except Exception:
            self._worker_sem.release()
            self.shutdown_request(request)
            raise

    def _process_guarded(self, request: Any, client_address: Any) -> None:
        try:
            self.process_request_thread(request, client_address)
        finally:
            self._worker_sem.release()


class LeaderboardRequestHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "RustyMetalLB/1.0"
    sys_version = ""

    def setup(self) -> None:
        self.request.settimeout(SOCKET_TIMEOUT_S)
        super().setup()

    def log_message(self, format: str, *args: Any) -> None:
        return

    @property
    def lb_server(self) -> LeaderboardHTTPServer:
        return self.server  # type: ignore[return-value]

    def _send_bytes(
        self, status: int, body: bytes, content_type: str,
        *, extra_headers: dict[str, str] | None = None, head_only: bool = False,
    ) -> None:
        self.close_connection = True
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        if not head_only and body:
            self.wfile.write(body)

    def _send_json(
        self, status: int, payload: dict[str, Any],
        *, extra_headers: dict[str, str] | None = None, head_only: bool = False,
    ) -> None:
        raw = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        self._send_bytes(status, raw, "application/json; charset=utf-8", extra_headers=extra_headers, head_only=head_only)

    def _serve_cached_feed(self, body: bytes, content_type: str, *, head_only: bool) -> None:
        etag = f'"{hashlib.sha256(body).hexdigest()[:32]}"'
        if _etag_matches(self.headers.get("If-None-Match"), etag):
            self.close_connection = True
            self.send_response(304)
            self.send_header("ETag", etag)
            self.send_header("Cache-Control", "max-age=60")
            self.send_header("Connection", "close")
            self.end_headers()
            return
        self._send_bytes(200, body, content_type, extra_headers={"Cache-Control": "max-age=60", "ETag": etag}, head_only=head_only)

    def _serve_static(self, filename: str, content_type: str, *, head_only: bool) -> None:
        target = (self.lb_server.web_root / filename).resolve()
        if not str(target).startswith(str(self.lb_server.web_root.resolve())) or not target.is_file():
            self._send_json(404, {"error": "not_found", "detail": "asset not found"}, head_only=head_only)
            return
        csp = (
            "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' data: blob:; "
            "connect-src 'self'; font-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
        )
        self._send_bytes(
            200, target.read_bytes(), content_type,
            extra_headers={"Content-Security-Policy": csp, "X-Frame-Options": "DENY"}, head_only=head_only,
        )

    def do_HEAD(self) -> None:
        self._handle_get_or_head(head_only=True)

    def do_GET(self) -> None:
        self._handle_get_or_head(head_only=False)

    def _handle_get_or_head(self, *, head_only: bool) -> None:
        parsed = urllib.parse.urlsplit(self.path)
        path = parsed.path
        try:
            if path in ("/api/v1/leaderboard", "/api/v1/leaderboard/"):
                params: dict[str, str] = {}
                for k, v in urllib.parse.parse_qsl(parsed.query, keep_blank_values=True):
                    if k in params:
                        raise BadRequestError(f"duplicate query parameter: {k}")
                    params[k] = v
                self._send_json(200, self.lb_server.db.query_leaderboard(params), head_only=head_only)
                return
            if path.startswith("/api/v1/leaderboard/"):
                detail = self.lb_server.db.get_submission_detail(path[len("/api/v1/leaderboard/"):])
                if detail is None:
                    self._send_json(404, {"error": "not_found", "detail": "submission not found"}, head_only=head_only)
                else:
                    self._send_json(200, detail, head_only=head_only)
                return
            if path == "/benchmarks.json":
                self._serve_cached_feed(render_benchmarks_json(self.lb_server.db), "application/json; charset=utf-8", head_only=head_only)
                return
            if path == "/llms.txt":
                self._serve_cached_feed(render_llms_txt(self.lb_server.db), "text/plain; charset=utf-8", head_only=head_only)
                return
            if path == "/llms-full.txt":
                self._serve_cached_feed(render_llms_full_txt(self.lb_server.db), "text/plain; charset=utf-8", head_only=head_only)
                return
            if path in ("/", "/index.html", "/leaderboard", "/leaderboard/", "/leaderboard/index.html"):
                self._serve_static("index.html", "text/html; charset=utf-8", head_only=head_only)
                return
            if path in ("/leaderboard.css", "/leaderboard/leaderboard.css"):
                self._serve_static("leaderboard.css", "text/css; charset=utf-8", head_only=head_only)
                return
            if path in ("/leaderboard.js", "/leaderboard/leaderboard.js"):
                self._serve_static("leaderboard.js", "application/javascript; charset=utf-8", head_only=head_only)
                return
            self._send_json(404, {"error": "not_found", "detail": "endpoint not found"}, head_only=head_only)
        except BadRequestError as exc:
            self._send_json(400, {"error": "bad_request", "detail": exc.detail}, head_only=head_only)
        except Exception:
            self._send_json(500, {"error": "internal_error"}, head_only=head_only)

    def do_POST(self) -> None:
        if urllib.parse.urlsplit(self.path).path not in ("/api/v1/leaderboard", "/api/v1/leaderboard/"):
            self._send_json(404, {"error": "not_found", "detail": "endpoint not found"})
            return
        if self.headers.get("Transfer-Encoding") is not None:
            self._send_json(411, {"error": "length_required"})
            return
        cl_headers = self.headers.get_all("Content-Length")
        if not cl_headers:
            self._send_json(411, {"error": "length_required"})
            return
        if len(cl_headers) != 1:
            self._send_json(400, {"error": "bad_request", "detail": "multiple Content-Length headers"})
            return
        cl_raw = cl_headers[0].strip()
        if not (cl_raw.isascii() and cl_raw.isdigit()):
            self._send_json(400, {"error": "bad_request", "detail": "invalid Content-Length"})
            return
        content_len = int(cl_raw)
        if content_len > MAX_BODY_BYTES:
            if content_len <= 65536:
                try:
                    _ = self.rfile.read(content_len)
                except OSError:
                    pass
            self._send_json(413, {"error": "payload_too_large", "max_bytes": MAX_BODY_BYTES})
            return
        if content_len < 1:
            self._send_json(400, {"error": "bad_request", "detail": "empty request body"})
            return
        try:
            body = self.rfile.read(content_len)
        except OSError:
            self._send_json(400, {"error": "bad_request", "detail": "request read timeout"})
            return
        if len(body) != content_len:
            self._send_json(400, {"error": "bad_request", "detail": "truncated request body"})
            return

        client_ip = resolve_client_ip(self.client_address[0], self.headers.get("X-Real-IP"))
        retry_after = self.lb_server.db.check_rate_limit(client_ip)
        if retry_after is not None:
            self._send_json(
                429, {"error": "rate_limited", "retry_after_s": retry_after},
                extra_headers={"Retry-After": str(retry_after)},
            )
            return

        try:
            decoded = _scan_json_depth_and_parse(body)
            _, db_rec = validate_and_canonicalize(decoded, allow_official_ci=False)
            created, sub_id = self.lb_server.db.insert_submission(db_rec)
        except BadRequestError as exc:
            self._send_json(400, {"error": "bad_request", "detail": exc.detail})
            return
        except ValidationError as exc:
            self._send_json(422, {"error": "validation_failed", "reason": exc.reason, "field": exc.field})
            return
        except CapacityExceededError:
            self._send_json(503, {"error": "capacity_exceeded", "max_rows": self.lb_server.db.max_rows})
            return
        except IdCollisionError:
            self._send_json(409, {"error": "id_collision"})
            return
        except Exception:
            self._send_json(500, {"error": "internal_error"})
            return

        self._send_json(
            201 if created else 200,
            {
                "status": "created" if created else "duplicate",
                "id": sub_id,
                "payload_sha256": db_rec["payload_sha256"],
                "permalink": f"/leaderboard/?id={sub_id}",
            },
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RustyMetal SQLite WAL Leaderboard Server")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8787, help="Bind port (default: 8787)")
    parser.add_argument("--db", default="/var/lib/rustymetal-lb/leaderboard.db", help="Path to SQLite leaderboard database")
    parser.add_argument("--web-root", default=str(DEFAULT_WEB_ROOT), help="Directory containing static leaderboard web assets")
    args = parser.parse_args(argv)

    db = LeaderboardDB(args.db)
    srv = LeaderboardHTTPServer((args.host, args.port), db, web_root=pathlib.Path(args.web_root))
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
