#!/usr/bin/env python3
"""Shared stdlib-only helpers for `scripts/bench_serve_profiles.py`.

Handles git/idle/binary-stamp guards, monotonic-clock SSE streaming with decode-progress
callbacks, Prometheus `/metrics` delta parsing (preserving `None` for missing series),
sampled process RSS, process-group server lifecycle, and parity ratio computation.
"""
import contextlib
import http.client
import json
import math
import os
import re
import signal
import socket
import statistics
import subprocess
import sys
import threading
import time

SCHEMA = "rustymetal-serve-profiles-v1"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_HOME = os.path.expanduser("~/models")
KNOWN_MODELS = {
    "qwen3-8b": "Qwen3-8B-GGUF/Qwen3-8B-Q6_K.gguf",
    "gemma4-26b": "Gemma-4-GGUF/gemma-4-26B-A4B-it-Q4_0.gguf",
    "qwen4": "qwen4/UD-Q6_K_XL/Qwen4-35B-A3B-abliterated-UD-Q6_K_XL-00001-of-00002.gguf",
}
SCENARIOS = ("coding_swarm", "best_of_n", "desktop_coexist", "batch_etl")
PROFILES = ("auto", "interactive", "code", "desktop", "team", "batch")
STAMP_NAME = "rustymetal-commit"
TARGET_SUBDIR = "bench-serve-profiles"
LOAD_AVG_MAX = float(os.environ.get("BENCH_MAX_LOAD_AVG", "4.0"))

PROMPT_UNIT = (
    "fn evaluate_tile_schedule(rows: usize, cols: usize, active: usize) -> usize { "
    "let slack = rows.saturating_sub(active); slack.max(16).min(cols) }\n"
)

# Prometheus counter names (rustymetal: colon namespace) tracked via before/after deltas.
RUSTYMETAL_COUNTERS = (
    ("piggyback_steps_total", "rustymetal:piggyback_steps_total"),
    ("piggyback_prefill_tokens_total", "rustymetal:piggyback_prefill_tokens_total"),
    ("piggyback_tile_capped_total", "rustymetal:piggyback_tile_capped_total"),
    ("decode_stalls_gt30ms_total", "rustymetal:decode_stalls_gt30ms_total"),
    ("decode_stalls_gt50ms_total", "rustymetal:decode_stalls_gt50ms_total"),
    ("radix_trunk_mma_dispatches_total", "rustymetal:radix_trunk_mma_dispatches_total"),
    ("radix_trunk_queries_batched_total", "rustymetal:radix_trunk_queries_batched_total"),
    ("radix_trunk_kv_bytes_saved_total", "rustymetal:radix_trunk_kv_bytes_saved_total"),
    ("prompt_tokens_total", "rustymetal:prompt_tokens_total"),
    ("tokens_predicted_total", "rustymetal:tokens_predicted_total"),
    ("n_decode_total", "rustymetal:n_decode_total"),
)

RUSTYMETAL_GAUGES = (
    ("kv_cache_tokens", "rustymetal:kv_cache_tokens"),
    ("kv_cache_usage_ratio", "rustymetal:kv_cache_usage_ratio"),
    ("radix_trunk_resident_bytes", "rustymetal:radix_trunk_resident_bytes"),
)

ACTIVE_RE = re.compile(r"(?:^|/|\s)(rustymetal|llama-server)(?:\s|$)")
PROM_LINE_RE = re.compile(r"^([A-Za-z_:][A-Za-z0-9_:]*)(?:\{[^}]*\})?\s+([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?|NaN|[+-]?Inf)")


def refuse(message):
    """Print `message` to stderr and exit 2 (pinned refusal exit code)."""
    print(message, file=sys.stderr)
    sys.exit(2)


def sh(*cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else ""


def resolve_model_path(name):
    rel = KNOWN_MODELS.get(name)
    return os.path.join(MODELS_HOME, rel) if rel else os.path.expanduser(name)


# --- git, idle, and commit-stamp guards -------------------------------------------------------

def tree_status(root):
    r = subprocess.run(["git", "-C", root, "status", "--porcelain"], capture_output=True, text=True)
    if r.returncode != 0:
        refuse(f"git status failed in {root}: {r.stderr.strip()}")
    return [line for line in r.stdout.splitlines() if line.strip()]


def require_clean_tree(root, allow_dirty=False):
    dirty = tree_status(root)
    if dirty and not allow_dirty:
        refuse("refusing to benchmark dirty working tree:\n" + "\n".join(dirty))
    if dirty:
        print("warning: benchmarking a dirty working tree (--allow-dirty):\n" + "\n".join(dirty), file=sys.stderr)
    return dirty


def git_head(root):
    r = subprocess.run(["git", "-C", root, "rev-parse", "HEAD"], capture_output=True, text=True)
    if r.returncode != 0 or not r.stdout.strip():
        refuse(f"cannot resolve HEAD in {root}: {r.stderr.strip()}")
    return r.stdout.strip()


def git_branch(root):
    r = subprocess.run(["git", "-C", root, "rev-parse", "--abbrev-ref", "HEAD"], capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else ""


def parse_active_processes(ps_text, self_pid=None):
    """Other `rustymetal` / `llama-server` processes from `ps -Ao pid=,pcpu=,command=` output."""
    hits = []
    for line in ps_text.splitlines():
        parts = line.split(None, 2)
        if len(parts) < 3:
            continue
        pid, _cpu, cmd = parts
        if self_pid is not None and pid.isdigit() and int(pid) == self_pid:
            continue
        if "bench_serve_profiles.py" in cmd or "bench_router_contention.py" in cmd:
            continue
        if re.search(r"\b(?:cargo|rustc|grep)\b", cmd):
            continue
        if ACTIVE_RE.search(cmd):
            hits.append(line.strip()[:160])
    return hits


def active_processes():
    out = subprocess.run(["ps", "-Ao", "pid=,pcpu=,command="], capture_output=True, text=True).stdout
    return parse_active_processes(out, self_pid=os.getpid())


def idle_problems(load1, procs, max_load=LOAD_AVG_MAX):
    problems = []
    if load1 > max_load:
        problems.append(f"1-min load average {load1:.2f} > {max_load:.2f}")
    if procs:
        problems.append("active rustymetal/llama-server processes: " + " | ".join(procs))
    return problems


def require_idle(skip=False, max_load=None):
    if skip:
        return {"skipped": True, "load1": None, "max_load": None}
    max_load = LOAD_AVG_MAX if max_load is None else max_load
    load1 = os.getloadavg()[0]
    procs = active_processes()
    problems = idle_problems(load1, procs, max_load)
    if problems:
        refuse("refusing to benchmark on a busy machine: " + "; ".join(problems) + " (use --skip-idle-check to override)")
    return {"skipped": False, "load1": load1, "max_load": max_load}


def commit_matches(recorded, expected):
    recorded, expected = recorded.strip().lower(), expected.strip().lower()
    if not recorded or not expected:
        return False
    if recorded.endswith("-dirty") and not expected.endswith("-dirty"):
        return False
    return recorded == expected or (len(recorded) >= 7 and expected.startswith(recorded)) or (
        len(expected) >= 7 and recorded.startswith(expected)
    )


def binary_commit(binary):
    """Commit recorded beside `binary`: `<binary>.commit` or `<target>/rustymetal-commit`."""
    parent = os.path.dirname(os.path.dirname(os.path.abspath(binary)))
    for stamp in (binary + ".commit", os.path.join(parent, STAMP_NAME)):
        try:
            with open(stamp) as f:
                text = f.read().strip()
        except OSError:
            continue
        if text:
            return text
    return None


def verify_binary(binary, expected_sha, label="HEAD"):
    """Verify `binary` exists, is executable, and has an explicit commit stamp matching `expected_sha`."""
    if not (os.path.isfile(binary) and os.access(binary, os.X_OK)):
        refuse(f"rustymetal binary is missing or not executable: {binary}")
    recorded = binary_commit(binary)
    if recorded is None:
        refuse(
            f"refusing to benchmark unverified rustymetal binary {binary}: no commit stamp matching {label} {expected_sha[:12]} "
            f"(write {binary}.commit or <target>/{STAMP_NAME}, or omit --server-bin to build into target/{TARGET_SUBDIR}/<commit>)"
        )
    if not commit_matches(recorded, expected_sha):
        shown = f"{recorded[:12]}-dirty" if recorded.endswith("-dirty") else recorded[:12]
        refuse(f"refusing to benchmark unverified rustymetal binary {binary}: stamp {shown} != {label} {expected_sha[:12]}")
    return recorded


def ensure_server_binary(root, harness_sha, server_bin=None, server_sha=None, dirty=()):
    """Resolve and verify the server binary independently of `harness_sha`."""
    expected_sha = server_sha.strip() if server_sha else harness_sha
    label = "server-sha" if server_sha else "HEAD"
    if server_bin is not None:
        binary = os.path.abspath(os.path.expanduser(server_bin))
        recorded = verify_binary(binary, expected_sha, label=label)
        return {"path": binary, "commit": recorded, "expected_sha": expected_sha, "built": False}
    if server_sha and not commit_matches(server_sha, harness_sha):
        refuse(
            f"refusing to build server for --server-sha {server_sha[:12]} != harness HEAD {harness_sha[:12]} "
            "without --server-bin"
        )
    is_dirty = bool(dirty)
    stamp_val = f"{harness_sha}-dirty" if is_dirty else harness_sha
    target = os.path.join(root, "target", TARGET_SUBDIR, f"{harness_sha}-dirty" if is_dirty else harness_sha)
    binary = os.path.join(target, "release", "rustymetal")
    stamp = os.path.join(target, STAMP_NAME)
    if not is_dirty and os.path.isfile(binary) and os.access(binary, os.X_OK):
        try:
            with open(stamp) as f:
                if commit_matches(f.read().strip(), harness_sha):
                    return {"path": binary, "commit": harness_sha, "expected_sha": harness_sha, "built": False}
        except OSError:
            pass
    print(f"building rustymetal at {stamp_val[:18]} into {target} ...", flush=True)
    env = dict(os.environ)
    env.pop("CARGO_TARGET_DIR", None)
    r = subprocess.run(["cargo", "build", "--release", "--bin", "rustymetal", "--target-dir", target], cwd=root, env=env)
    if r.returncode != 0 or not os.path.isfile(binary):
        sys.exit(f"cargo build failed (exit {r.returncode}); refusing to benchmark without a verified binary")
    os.makedirs(target, exist_ok=True)
    with open(stamp, "w") as f:
        f.write(stamp_val + "\n")
    return {"path": binary, "commit": stamp_val, "expected_sha": harness_sha, "built": True}


def verify_llama_server(path):
    """Resolve and validate `llama-server` executable or exit 2 with pinned message."""
    if not path:
        refuse("llama-server binary not found: llama-server")
    expanded = os.path.expanduser(path)
    if os.path.sep in expanded:
        if not (os.path.isfile(expanded) and os.access(expanded, os.X_OK)):
            refuse(f"llama-server binary not found: {path}")
        return os.path.abspath(expanded)
    import shutil
    found = shutil.which(expanded)
    if not found:
        refuse(f"llama-server binary not found: {path}")
    return os.path.abspath(found)


def parse_sw_vers(text):
    ver = re.search(r"ProductVersion:\s*(\S+)", text)
    build = re.search(r"BuildVersion:\s*(\S+)", text)
    if not ver:
        return ""
    return f"{ver[1]} ({build[1]})" if build else ver[1]


def machine_info():
    mem = sh("sysctl", "-n", "hw.memsize")
    return {
        "cpu": sh("sysctl", "-n", "machdep.cpu.brand_string"),
        "memory_bytes": int(mem) if mem.isdigit() else None,
        "macos": parse_sw_vers(sh("sw_vers")),
    }


# --- percentile, stall, and Prometheus telemetry helpers --------------------------------------

def percentile_ms(values, pct):
    """Nearest-rank percentile in `[0, 100]`; `None` when `values` is empty."""
    if not values:
        return None
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return ordered[idx]


def summarize_ms(values):
    vals = [v for v in values if v is not None]
    if not vals:
        return {"n": 0, "p50_ms": None, "p95_ms": None, "p99_ms": None, "max_ms": None}
    return {
        "n": len(vals),
        "p50_ms": percentile_ms(vals, 50),
        "p95_ms": percentile_ms(vals, 95),
        "p99_ms": percentile_ms(vals, 99),
        "max_ms": max(vals),
    }


def itl_from_arrivals(arrivals):
    """Inter-delta latencies in milliseconds from monotonic timestamps."""
    return [(arrivals[i + 1] - arrivals[i]) * 1000.0 for i in range(len(arrivals) - 1)]


def stalls_summary_from_itl(itl_ms):
    gt30 = [d for d in itl_ms if d > 30.0]
    gt50 = [d for d in itl_ms if d > 50.0]
    return {
        "sse_delta_itl_gt30ms_count": len(gt30),
        "sse_delta_itl_gt50ms_count": len(gt50),
        "max_itl_ms": max(itl_ms) if itl_ms else None,
        "p50_itl_ms": percentile_ms(itl_ms, 50),
        "p95_itl_ms": percentile_ms(itl_ms, 95),
        "p99_itl_ms": percentile_ms(itl_ms, 99),
    }


def parse_prometheus_text(text):
    """Parse Prometheus exposition lines into `{metric_name: float}` (first unlabeled/seen value)."""
    out = {}
    if not text:
        return out
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        m = PROM_LINE_RE.match(s)
        if not m:
            continue
        name, raw_val = m.group(1), m.group(2)
        if "{" in s.split()[0]:
            continue
        try:
            val = float(raw_val)
        except ValueError:
            continue
        if math.isfinite(val):
            out[name] = val
    return out


def metrics_delta(before, after, engine="rustymetal"):
    """Compute counter deltas and post-run gauges; emit `None` (never `0`) when missing or non-rustymetal."""
    if engine != "rustymetal":
        return {
            "counters": {k: None for k, _ in RUSTYMETAL_COUNTERS},
            "gauges": {k: None for k, _ in RUSTYMETAL_GAUGES},
        }
    counters = {}
    for key, prom_name in RUSTYMETAL_COUNTERS:
        if before is not None and after is not None and prom_name in before and prom_name in after:
            counters[key] = max(0.0, after[prom_name] - before[prom_name])
        else:
            counters[key] = None
    gauges = {}
    for key, prom_name in RUSTYMETAL_GAUGES:
        if after is not None and prom_name in after:
            gauges[key] = after[prom_name]
        else:
            gauges[key] = None
    return {"counters": counters, "gauges": gauges}


def sample_process_rss_bytes(pid):
    """Sample process RSS in bytes via `ps -o rss= -p <pid>`, or `None` if unavailable."""
    if not pid:
        return None
    r = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True)
    if r.returncode != 0:
        return None
    txt = r.stdout.strip()
    return int(txt) * 1024 if txt.isdigit() else None


class RssSampler:
    """Sample process RSS at start, periodically during a workload, and at end."""

    def __init__(self, pid, interval_s=0.25):
        self.pid = pid
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread = None
        self.samples = []
        self.start = None
        self.end = None

    def _record(self):
        val = sample_process_rss_bytes(self.pid)
        if val is not None:
            self.samples.append(val)
        return val

    def _loop(self):
        while not self._stop.wait(self.interval_s):
            self._record()

    def __enter__(self):
        if self.pid:
            self.start = self._record()
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *_):
        if self._thread is not None:
            self._stop.set()
            self._thread.join(timeout=2.0)
            self.end = self._record()

    def summary(self):
        return {
            "start": self.start,
            "end": self.end,
            "sampled_peak": max(self.samples) if self.samples else None,
            "samples": len(self.samples),
        }


def parity_ratio(candidate_val, baseline_val):
    """Return `candidate / baseline` only when both are finite positive numbers, else `None`."""
    if candidate_val is None or baseline_val is None:
        return None
    if not (math.isfinite(candidate_val) and math.isfinite(baseline_val)) or baseline_val <= 0 or candidate_val <= 0:
        return None
    return candidate_val / baseline_val


# --- HTTP / monotonic SSE streaming client ----------------------------------------------------

def http_request(port, method, path, body=None, timeout=120):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        if body is None:
            conn.request(method, path)
        else:
            conn.request(method, path, json.dumps(body), {"Content-Type": "application/json"})
        resp = conn.getresponse()
        return resp.status, resp.read().decode("utf-8", "replace")
    finally:
        conn.close()


def fetch_metrics(port, timeout=10):
    try:
        status, body = http_request(port, "GET", "/metrics", timeout=timeout)
        if status == 200:
            return parse_prometheus_text(body)
    except OSError:
        pass
    return None


def fetch_json_opt(port, path, timeout=10):
    try:
        status, body = http_request(port, "GET", path, timeout=timeout)
        if status == 200:
            return json.loads(body)
    except (OSError, json.JSONDecodeError):
        pass
    return None


def tokenize_count(port, text):
    status, data = http_request(port, "POST", "/tokenize", {"content": text}, timeout=60)
    if status != 200:
        return None
    obj = json.loads(data)
    toks = obj.get("tokens")
    return len(toks) if isinstance(toks, list) else None


def calibrate_text(port, target_tokens, unit=PROMPT_UNIT):
    """Calibrate a repeated prompt to at least `target_tokens` via `/tokenize`."""
    one = tokenize_count(port, unit)
    if one is None or one <= 0:
        # Fallback when server lacks `/tokenize` (e.g., older llama-server configs).
        approx_unit_toks = max(1, len(unit.split()))
        reps = max(1, (target_tokens + approx_unit_toks - 1) // approx_unit_toks)
        return unit * reps, target_tokens, False
    lo, hi = 1, max(1, (target_tokens + one - 1) // one)
    while True:
        cnt = tokenize_count(port, unit * hi)
        if cnt is None or cnt <= 0:
            raise RuntimeError(f"/tokenize failed during prompt calibration at {hi} repetitions")
        if cnt >= target_tokens:
            break
        lo, hi = hi, hi * 2
    while lo < hi:
        mid = (lo + hi) // 2
        cnt = tokenize_count(port, unit * mid)
        if cnt is None or cnt <= 0:
            raise RuntimeError(f"/tokenize failed during prompt calibration at {mid} repetitions")
        if cnt >= target_tokens:
            hi = mid
        else:
            lo = mid + 1
    text = unit * lo
    final_cnt = tokenize_count(port, text)
    if final_cnt is None or final_cnt <= 0:
        raise RuntimeError("/tokenize failed on final calibrated prompt")
    return text, final_cnt, True


def _extract_visible_delta(obj):
    choices = obj.get("choices") or []
    if not choices:
        return "", None
    ch = choices[0]
    finish = ch.get("finish_reason")
    if isinstance(ch.get("text"), str):
        return ch["text"], finish
    delta = ch.get("delta")
    if isinstance(delta, dict):
        pieces = []
        for k in ("content", "reasoning_content"):
            v = delta.get(k)
            if isinstance(v, str) and v:
                pieces.append(v)
        return "".join(pieces), finish
    return "", finish


def stream_completion(port, body, timeout=600, endpoint="/v1/completions", on_visible_delta=None):
    """Stream SSE completion using `time.monotonic()`; fail closed on non-200, 0-token, or truncation."""
    req_body = dict(body)
    req_body["stream"] = True
    req_body.setdefault("stream_options", {"include_usage": True})
    t0 = time.monotonic()
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    arrivals = []
    usage = {}
    finish_reason = None
    saw_done = False
    try:
        conn.request(
            "POST",
            endpoint,
            json.dumps(req_body),
            {"Content-Type": "application/json", "Accept": "text/event-stream"},
        )
        resp = conn.getresponse()
        if resp.status != 200:
            err_body = resp.read().decode("utf-8", "replace")[:400]
            raise RuntimeError(f"{endpoint} failed ({resp.status}): {err_body}")
        for raw in resp:
            now = time.monotonic()
            line = raw.decode("utf-8", "replace").strip()
            if not line or line.startswith(":") or not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if not payload:
                continue
            if payload == "[DONE]":
                saw_done = True
                break
            try:
                obj = json.loads(payload)
            except json.JSONDecodeError:
                continue
            if "error" in obj:
                raise RuntimeError(f"{endpoint} error: {obj['error']}")
            if isinstance(obj.get("usage"), dict):
                usage = obj["usage"]
            vis, fin = _extract_visible_delta(obj)
            if fin is not None:
                finish_reason = fin
            if vis:
                arrivals.append(now)
                if on_visible_delta is not None:
                    on_visible_delta(len(arrivals), now)
        t_end = time.monotonic()
    finally:
        conn.close()

    comp_toks = usage.get("completion_tokens")
    if not saw_done:
        raise RuntimeError(f"{endpoint} stream truncated before [DONE]")
    if isinstance(comp_toks, bool) or (comp_toks is not None and (not isinstance(comp_toks, int) or comp_toks <= 0)):
        raise RuntimeError(f"{endpoint} stream emitted 0 tokens (usage.completion_tokens={comp_toks!r})")
    if not arrivals and comp_toks is None:
        raise RuntimeError(f"{endpoint} stream emitted 0 tokens")

    details = usage.get("prompt_tokens_details") or {}
    itl_ms = itl_from_arrivals(arrivals)
    ttft_ms = (arrivals[0] - t0) * 1000.0 if arrivals else None
    wall_s = max(1e-9, t_end - t0)
    return {
        "t_start": t0,
        "t_first_delta": arrivals[0] if arrivals else None,
        "t_last_delta": arrivals[-1] if arrivals else None,
        "t_end": t_end,
        "wall_s": wall_s,
        "visible_deltas": len(arrivals),
        "sse_delta_ttft_ms": ttft_ms,
        "sse_delta_itl_ms": itl_ms,
        "stalls": stalls_summary_from_itl(itl_ms),
        "finish_reason": finish_reason,
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": comp_toks,
        "prompt_token_reuse_tokens": details.get("cached_tokens"),
    }


# --- server process lifecycle -----------------------------------------------------------------

def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def read_tail(path, lines=40):
    try:
        with open(path, "r", errors="replace") as f:
            return "".join(f.readlines()[-lines:]).rstrip()
    except OSError:
        return "(no server log)"


def _pgroup_alive(pgid):
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def kill_process_group(proc, timeout_s=15.0, poll_interval_s=0.05):
    """Terminate a spawned server process group (leader + descendants): SIGTERM -> poll pgid -> SIGKILL."""
    if proc is None:
        return
    pgid = proc.pid
    with contextlib.suppress(ProcessLookupError):
        os.killpg(pgid, signal.SIGTERM)
    deadline = time.monotonic() + max(0.0, timeout_s)
    while True:
        if proc.poll() is None:
            remaining = deadline - time.monotonic()
            if remaining > 0:
                with contextlib.suppress(subprocess.TimeoutExpired):
                    proc.wait(timeout=min(poll_interval_s, remaining))
        if proc.poll() is not None and not _pgroup_alive(pgid):
            return
        if time.monotonic() >= deadline:
            break
        time.sleep(min(poll_interval_s, max(0.0, deadline - time.monotonic())))
    with contextlib.suppress(ProcessLookupError):
        os.killpg(pgid, signal.SIGKILL)
    with contextlib.suppress(subprocess.TimeoutExpired):
        proc.wait(timeout=5.0)
    kill_deadline = time.monotonic() + 2.0
    while _pgroup_alive(pgid) and time.monotonic() < kill_deadline:
        time.sleep(min(poll_interval_s, 0.05))


def wait_server_ready(port, proc, log_path, engine, timeout_s=1800):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"{engine} exited ({proc.returncode}) before ready:\n{read_tail(log_path)}")
        try:
            status, body = http_request(port, "GET", "/health", timeout=5)
            if status == 200:
                try:
                    h = json.loads(body)
                except json.JSONDecodeError:
                    h = {}
                if h.get("status") in (None, "ok", "ready"):
                    return h
        except OSError:
            pass
        time.sleep(1.0)
    raise RuntimeError(f"{engine} did not become ready within {timeout_s}s:\n{read_tail(log_path)}")


class ServerProcess:
    """Spawn `rustymetal serve` or `llama-server` in its own process group with guaranteed teardown."""

    def __init__(self, cmd, port, workdir, engine="rustymetal", ready_timeout_s=1800):
        self.cmd = list(cmd)
        self.port = port
        self.workdir = workdir
        self.engine = engine
        self.ready_timeout_s = ready_timeout_s
        self.proc = None
        self.log = None
        self._terminated = False
        self.log_path = os.path.join(workdir, f"{engine}-{port}.log")

    def __enter__(self):
        self._terminated = False
        try:
            self.log = open(self.log_path, "w")
            self.proc = subprocess.Popen(
                self.cmd,
                stdout=self.log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            wait_server_ready(self.port, self.proc, self.log_path, self.engine, self.ready_timeout_s)
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *_):
        try:
            if self.proc is not None and not self._terminated:
                self._terminated = True
                kill_process_group(self.proc)
        finally:
            if self.log is not None:
                self.log.close()
                self.log = None


def rustymetal_serve_cmd(binary, model_path, port, profile, slots, ctx_size, prefill_chunk=None, coop_chunk=None, extra=()):
    cmd = [
        binary, "serve", "-m", model_path,
        "--host", "127.0.0.1", "--port", str(port),
        "--slots", str(slots), "--ctx-size", str(ctx_size),
        "--profile", profile, "--metrics",
    ]
    if prefill_chunk is not None:
        cmd.extend(["--prefill-chunk", str(prefill_chunk)])
    if coop_chunk is not None:
        cmd.extend(["--coop-prefill-chunk", str(coop_chunk)])
    cmd.extend(extra)
    return cmd


def llama_server_cmd(binary, model_path, port, slots, ctx_size):
    return [
        binary, "-m", model_path,
        "--host", "127.0.0.1", "--port", str(port),
        "--parallel", str(slots), "--ctx-size", str(ctx_size),
        "--metrics",
    ]


def median_or_none(vals):
    xs = [x for x in vals if x is not None]
    return statistics.median(xs) if xs else None
