#!/usr/bin/env python3
"""Ingest `benchmarks/history.jsonl` into the SQLite leaderboard as `official_ci`.

Strict allowlist projection: explicitly drops `model_path`, `error`, `commit_subject`,
`llama_version`, and all non-`ok` rows, merges CI host metadata from `--ci-host`
(default `/etc/rustymetal-lb/ci-host.json`), and validates every projected record
through `lb_server.validate_and_canonicalize(..., allow_official_ci=True)` (same zero-PII
and physics guards as public `POST`). Pure Python 3 stdlib only.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
from typing import Any

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from lb_server import (  # noqa: E402
    CanonFloat,
    LeaderboardDB,
    SCHEMA_VERSION,
    compute_payload_sha256,
    validate_and_canonicalize,
)

DEFAULT_CI_HOST_PATH = "/etc/rustymetal-lb/ci-host.json"
DEFAULT_DB_PATH = "/var/lib/rustymetal-lb/leaderboard.db"
DEFAULT_HISTORY_PATH = "benchmarks/history.jsonl"

# Explicit active/total ratios for MoE models whose bare `model_key` omits `-<total>B-A<active>B`.
KNOWN_MOE_ACTIVE_RATIOS: dict[str, float] = {
    "gpt-oss-20b": 3.6 / 21.0,
    "gpt-oss-120b": 5.1 / 117.0,
    "glm-4.7-flash": 3.0 / 30.0,
    "mixtral-8x7b": 13.0 / 47.0,
    "mixtral-8x22b": 39.0 / 141.0,
    "deepseek-v2-lite": 2.4 / 16.0,
}

MOE_SLUG_RE = re.compile(r"(?:^|-)(\d+(?:\.\d+)?)B-A(\d+(?:\.\d+)?)B(?:-|$)", re.IGNORECASE)
QUANT_TAIL_RE = re.compile(
    r"-((?:UD-)?(?:PTQ\d+_\d+|NVFP4|MXFP4|BF16|F16|F32|IQ\d+_[A-Z0-9_]+|Q\d+_[A-Z0-9_]+))$",
    re.IGNORECASE,
)


def infer_model_family_and_quant(model_key: str) -> tuple[str, str]:
    """Derive clean non-PII `(model_family, quant)` tokens from a bare `model_key` slug."""
    mk_low = model_key.lower()
    if "qwen4" in mk_low:
        family = "qwen4"
    elif "qwen3.5" in mk_low or "qwen35" in mk_low:
        family = "qwen3.5"
    elif "qwen3" in mk_low:
        family = "qwen3"
    elif "qwen" in mk_low:
        family = "qwen"
    elif "gemma-4" in mk_low or "gemma4" in mk_low:
        family = "gemma4"
    elif "gemma" in mk_low:
        family = "gemma"
    elif "glm-4" in mk_low or "glm4" in mk_low:
        family = "glm4"
    elif "muse" in mk_low:
        family = "muse"
    elif "inkling" in mk_low:
        family = "inkling"
    elif "lfm2" in mk_low:
        family = "lfm2"
    elif "gpt-oss" in mk_low:
        family = "gpt-oss"
    elif "bonsai" in mk_low:
        family = "bonsai"
    elif "mistral" in mk_low:
        family = "mistral"
    elif "mixtral" in mk_low:
        family = "mixtral"
    elif "deepseek" in mk_low:
        family = "deepseek"
    elif "llama" in mk_low:
        family = "llama"
    else:
        family = model_key.split("-", 1)[0].lower() or "unknown"

    m = QUANT_TAIL_RE.search(model_key)
    quant = m.group(1).upper() if m else "UNKNOWN"
    return family, quant


def estimate_active_bytes(
    model_key: str, file_bytes: int, ci_host: dict[str, Any]
) -> int:
    """Compute `active_bytes <= file_bytes` for CI history rows without GGUF header metadata."""
    overrides = ci_host.get("active_bytes_by_model")
    if isinstance(overrides, dict) and model_key in overrides:
        ov = overrides[model_key]
        if type(ov) is int and 1 <= ov <= file_bytes:
            return ov

    m = MOE_SLUG_RE.search(model_key)
    if m:
        total_b = float(m.group(1))
        active_b = float(m.group(2))
        if total_b > 0.0 and 0.0 < active_b <= total_b:
            return max(1, min(file_bytes, int(round(file_bytes * (active_b / total_b)))))

    mk_low = model_key.lower()
    for prefix, ratio in KNOWN_MOE_ACTIVE_RATIOS.items():
        if prefix in mk_low:
            return max(1, min(file_bytes, int(round(file_bytes * ratio))))

    return file_bytes


def load_ci_host(ci_host_path: pathlib.Path) -> dict[str, Any]:
    raw = json.loads(ci_host_path.read_text(encoding="utf-8"))
    if type(raw) is not dict:
        raise ValueError("ci-host config must be a JSON object")
    for req in ("chip", "model_id", "ram_gb", "macos_version", "gpu_cores"):
        if req not in raw:
            raise ValueError(f"ci-host config missing required key: {req}")
    return raw


def project_history_row(raw_row: dict[str, Any], ci_host: dict[str, Any]) -> dict[str, Any] | None:
    """Allowlist-project one `benchmarks/history.jsonl` row into a `rustymetal-lb-v1` payload.

    Returns `None` if `status != "ok"` or `rustmlx` metrics are empty.
    Explicitly ignores `model_path`, `error`, `commit_subject`, `llama_version`, etc.
    """
    if raw_row.get("status") != "ok":
        return None
    rmx = raw_row.get("rustmlx")
    if type(rmx) is not dict or not rmx:
        return None
    if rmx.get("tg64") is None or rmx.get("pp512") is None or rmx.get("footprint_gb") is None:
        return None

    # Allowlisted fields ONLY — never touch `model_path`, `error`, `commit_subject`, `llama_version`.
    ts_val = int(raw_row["ts"])
    commit_sha = str(raw_row["commit"]).strip().lower()
    model_key = str(raw_row["model_key"]).strip()
    size_gb = float(raw_row["size_gb"])
    file_bytes = max(1, int(round(size_gb * 1_000_000_000)))
    active_bytes = estimate_active_bytes(model_key, file_bytes, ci_host)
    family, quant = infer_model_family_and_quant(model_key)

    decode_tps = CanonFloat(float(rmx["tg64"]))
    prefill_tps = CanonFloat(float(rmx["pp512"]))
    peak_rss_mb = CanonFloat(float(rmx["footprint_gb"]) * 1024.0)
    swap_mb = CanonFloat(0.0)

    ratio_obj = raw_row.get("ratio")
    llama_ratio: CanonFloat | None = None
    if type(ratio_obj) is dict and ratio_obj.get("tg64") is not None:
        llama_ratio = CanonFloat(float(ratio_obj["tg64"]))

    canon_without_hash: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "client_ts": ts_val,
        "provenance_tier": "official_ci",
        "hardware": {
            "chip": str(ci_host["chip"]),
            "model_id": str(ci_host["model_id"]),
            "ram_gb": ci_host["ram_gb"],
            "macos_version": str(ci_host["macos_version"]),
            "gpu_cores": ci_host["gpu_cores"],
        },
        "engine": {
            "rustymetal_version": str(ci_host.get("rustymetal_version", "0.5.0")),
            "git_sha": commit_sha,
            "exec_mode": str(ci_host.get("exec_mode", "fast")),
            "kv_quant": str(ci_host.get("kv_quant", "auto")),
            "spec_mode": str(ci_host.get("spec_mode", "none")),
        },
        "model": {
            "model_name": model_key,
            "model_family": family,
            "quant": quant,
            "format": str(ci_host.get("format", "gguf")),
            "file_bytes": file_bytes,
            "active_bytes": active_bytes,
        },
        "metrics": {
            "decode_tps": decode_tps,
            "decode_long_tps": None,
            "prefill_tps": prefill_tps,
            "ctx_len": int(ci_host.get("ctx_len", 512)),
            "hot_ttft_ms": None,
            "peak_rss_mb": peak_rss_mb,
            "swap_mb": swap_mb,
            "llama_cpp_ratio": llama_ratio,
        },
        "eval": {
            "suite_version": None,
            "passed": 0,
            "total": 0,
            "eval_sha256": None,
            "gates": [],
        },
    }
    payload_sha = compute_payload_sha256(canon_without_hash)

    # Build plain JSON-typed dict and run the exact same server validator (zero-PII + physics + hash).
    wire_payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "client_ts": ts_val,
        "provenance_tier": "official_ci",
        "hardware": dict(canon_without_hash["hardware"]),
        "engine": dict(canon_without_hash["engine"]),
        "model": dict(canon_without_hash["model"]),
        "metrics": {
            "decode_tps": decode_tps.value,
            "decode_long_tps": None,
            "prefill_tps": prefill_tps.value,
            "ctx_len": int(ci_host.get("ctx_len", 512)),
            "hot_ttft_ms": None,
            "peak_rss_mb": peak_rss_mb.value,
            "swap_mb": swap_mb.value,
            "llama_cpp_ratio": llama_ratio.value if llama_ratio is not None else None,
        },
        "eval": {
            "suite_version": None,
            "passed": 0,
            "total": 0,
            "eval_sha256": None,
            "gates": [],
        },
        "payload_sha256": payload_sha,
    }
    _, db_rec = validate_and_canonicalize(wire_payload, allow_official_ci=True)
    return db_rec


def sync_history_file(
    history_path: pathlib.Path,
    ci_host: dict[str, Any],
    db: LeaderboardDB | None = None,
) -> dict[str, int]:
    scanned = 0
    eligible = 0
    inserted = 0
    duplicates = 0
    skipped = 0

    with history_path.open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            scanned += 1
            raw_row = json.loads(line)
            if type(raw_row) is not dict:
                skipped += 1
                continue
            db_rec = project_history_row(raw_row, ci_host)
            if db_rec is None:
                skipped += 1
                continue
            eligible += 1
            if db is not None:
                created, _ = db.insert_submission(db_rec, submitted_at=db_rec["client_ts"])
                if created:
                    inserted += 1
                else:
                    duplicates += 1

    return {
        "scanned": scanned,
        "eligible": eligible,
        "inserted": inserted,
        "duplicates": duplicates,
        "skipped": skipped,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Sync benchmarks/history.jsonl into RustyMetal SQLite leaderboard as official_ci"
    )
    parser.add_argument(
        "--history", default=DEFAULT_HISTORY_PATH, help="Path to benchmarks/history.jsonl"
    )
    parser.add_argument("--db", default=DEFAULT_DB_PATH, help="Path to SQLite leaderboard.db")
    parser.add_argument(
        "--ci-host",
        default=DEFAULT_CI_HOST_PATH,
        help="Path to CI host hardware metadata JSON (default: /etc/rustymetal-lb/ci-host.json)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and project all eligible rows without opening or mutating SQLite",
    )
    args = parser.parse_args(argv)

    ci_host = load_ci_host(pathlib.Path(args.ci_host))
    db = None if args.dry_run else LeaderboardDB(args.db)
    summary = sync_history_file(pathlib.Path(args.history), ci_host, db=db)
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
