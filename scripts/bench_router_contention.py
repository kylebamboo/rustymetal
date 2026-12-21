#!/usr/bin/env python3
"""Multi-model router contention baseline (`docs/ROADMAP.md` item 1). Python stdlib only.

  scripts/bench_router_contention.py [--out FILE] [--bin PATH] [--allow-dirty] [--skip-idle-check]

Runs `rustymetal serve` with a small model and a large model in one router process and, for every
large-model `prefill_chunk` in `256, 512, 1024, 2048` (3 repeats each), measures:

  1. solo small-model decode tok/s,
  2. uncontended large-model 4k TTFT,
  3. contended small-model decode + large-model 4k TTFT, recording every decode inter-token
     stall `> 50.0 ms` in chronological order (timestamp, duration ms, count, max, p95).

Results go to structured JSON (`--out`, default `bench-router-contention.json`): commit, CPU,
memory_bytes, macOS (`sw_vers`), binary stamp, config and the per-chunk measurements.

Guards:
- A dirty git working tree is refused (exit 2, `refusing to benchmark dirty working tree`);
  `--allow-dirty` permits it for dev runs.
- The `rustymetal` binary is verified against the checked-out `HEAD` commit: `--bin PATH` must be
  stamped (`<path>.commit` or `<target-dir>/rustymetal-commit`) or live in a commit-tagged path;
  without `--bin` the script builds `rustymetal` into `<repo>/target/bench-router-contention/<commit>`
  (with its stamp) and reuses that build. A shared, unverified `target/release` binary is refused.
- The machine must be idle (no other `rustymetal`/`llama-server` process, 1-min load average at most
  `BENCH_MAX_LOAD_AVG`, default 4.0) unless `--skip-idle-check` is given.

Options: `--small-model NAME|PATH` (default `qwen3-8b`), `--large-model NAME|PATH` (default `qwen4`),
`--chunks 256,512,1024,2048`, `--repeats 3`, `--tokens 512` (small-model decode length),
`--prompt-tokens 4096` (large-model prompt length), `--threshold-ms 50.0`, `--timeout 600`.
"""
import contextlib, errno, http.client, json, math, os, re, shutil, signal, socket, statistics, subprocess, sys, tempfile, threading, time

SCHEMA = "rustymetal-router-contention-v1"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HOME = os.path.expanduser("~/models")
MODELS = {
    "qwen3-8b": "Qwen3-8B-GGUF/Qwen3-8B-Q4_K_M.gguf",
    "qwen4": "qwen4/UD-Q6_K_XL/Qwen4-35B-A3B-abliterated-UD-Q6_K_XL-00001-of-00002.gguf",
    "glm47-flash": "GLM-4.7-Flash-GGUF/GLM-4.7-Flash-UD-Q4_K_XL.gguf",
    "mistral-small4": "Mistral-Small-4-GGUF/mistralai_Mistral-Small-4-119B-2603-Q4_K_M-00001-of-00002.gguf",
}
DEFAULT_SMALL, DEFAULT_LARGE = "qwen3-8b", "qwen4"
CHUNKS, REPEATS, SMALL_TOKENS, LARGE_PROMPT_TOKENS = [256, 512, 1024, 2048], 3, 512, 4096
STALL_THRESHOLD_MS, OVERLAP_DELAY_S = 50.0, 0.1
LOAD_AVG_MAX = float(os.environ.get("BENCH_MAX_LOAD_AVG", "4.0"))
STAMP_NAME, TARGET_SUBDIR = "rustymetal-commit", "bench-router-contention"
SMALL_PROMPT = ("Explain, step by step and in plain words, how a transformer language model turns a "
                "prompt into text.\n\n")
PROMPT_UNIT = ("The quick brown fox jumps over the lazy dog. Pack my box with five dozen liquor jugs. "
               "How vexingly quick daft zebras jump. ")

def refuse(message):
    """Print `message` to stderr and exit 2 (the refusal code pinned for the benchmark guards)."""
    print(message, file=sys.stderr)
    sys.exit(2)

def sh(*cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else ""

def model_path(name):
    p = MODELS.get(name)
    return os.path.join(HOME, p) if p else os.path.expanduser(name)

# --- git guards -------------------------------------------------------------------------------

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

# --- idle-machine check -----------------------------------------------------------------------

ACTIVE_RE = re.compile(r"(?:^|/|\s)(rustymetal|llama-server)(?:\s|$)")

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
        if "bench_router_contention.py" in cmd or re.search(r"\b(?:cargo|rustc|grep)\b", cmd):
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

# --- binary commit verification ---------------------------------------------------------------

def commit_matches(recorded, head):
    recorded, head = recorded.strip().lower(), head.strip().lower()
    if not recorded or not head:
        return False
    return recorded == head or (len(recorded) >= 7 and head.startswith(recorded))

def binary_commit(binary):
    """Commit recorded beside `binary`: `<binary>.commit`, or `<target>/rustymetal-commit` for a
    binary at `<target>/release/rustymetal`; None when neither exists."""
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

def verify_binary(binary, head):
    """Accept `binary` only when its commit stamp or commit-tagged path matches `head`."""
    if not (os.path.isfile(binary) and os.access(binary, os.X_OK)):
        refuse(f"rustymetal binary is missing or not executable: {binary}")
    recorded = binary_commit(binary)
    if recorded is not None:
        if not commit_matches(recorded, head):
            shown = f"{recorded[:12]}-dirty" if recorded.endswith("-dirty") else recorded[:12]
            refuse(f"refusing to benchmark unverified rustymetal binary {binary}: stamp {shown} != HEAD {head[:12]}")
        return head
    tagged_re = rf"(?<![0-9a-f]){re.escape(head[:7].lower())}[0-9a-f]*(?!-dirty)(?![0-9a-f])"
    if re.search(tagged_re, os.path.abspath(binary).lower()):
        return head
    refuse(f"refusing to benchmark unverified rustymetal binary {binary}: no commit stamp matching HEAD {head[:12]} "
           f"(pass --bin from a commit-tagged build, or omit --bin to build into target/{TARGET_SUBDIR}/<commit>)")

def bench_target_dir(root, head, dirty=False):
    return os.path.join(root, "target", TARGET_SUBDIR, f"{head}-dirty" if dirty else head)

def ensure_binary(root, head, bin_path=None, dirty=()):
    """`--bin PATH` verified against HEAD, else build into a commit-tagged target dir and reuse clean builds."""
    if bin_path is not None:
        binary = os.path.abspath(os.path.expanduser(bin_path))
        return {"path": binary, "commit": verify_binary(binary, head), "built": False}
    is_dirty = bool(dirty)
    stamp_val = f"{head}-dirty" if is_dirty else head
    target = bench_target_dir(root, head, dirty=is_dirty)
    binary = os.path.join(target, "release", "rustymetal")
    stamp = os.path.join(target, STAMP_NAME)
    if not is_dirty and os.path.isfile(binary) and os.access(binary, os.X_OK):
        try:
            with open(stamp) as f:
                if commit_matches(f.read().strip(), head):
                    return {"path": binary, "commit": head, "built": False}
        except OSError:
            pass
    label = f"{head[:12]}-dirty" if is_dirty else head[:12]
    print(f"building rustymetal at {label} into {target} ...", flush=True)
    env = dict(os.environ)
    env.pop("CARGO_TARGET_DIR", None)  # the commit-tagged --target-dir is the build location
    r = subprocess.run(["cargo", "build", "--release", "--bin", "rustymetal", "--target-dir", target], cwd=root, env=env)
    if r.returncode != 0 or not os.path.isfile(binary):
        sys.exit(f"cargo build failed (exit {r.returncode}); refusing to benchmark without a verified binary")
    os.makedirs(target, exist_ok=True)
    with open(stamp, "w") as f:
        f.write(stamp_val + "\n")
    return {"path": binary, "commit": stamp_val, "built": True}

def parse_sw_vers(text):
    ver = re.search(r"ProductVersion:\s*(\S+)", text)
    build = re.search(r"BuildVersion:\s*(\S+)", text)
    if not ver:
        return ""
    return f"{ver[1]} ({build[1]})" if build else ver[1]

def machine_info(head):
    mem = sh("sysctl", "-n", "hw.memsize")
    return {"commit": head, "cpu": sh("sysctl", "-n", "machdep.cpu.brand_string"),
            "memory_bytes": int(mem) if mem.isdigit() else None, "macos": parse_sw_vers(sh("sw_vers"))}

# --- stall extraction and statistics ----------------------------------------------------------

def p95_ms(durations):
    """Nearest-rank 95th percentile; 0.0 when there are no stalls."""
    if not durations:
        return 0.0
    ordered = sorted(durations)
    return ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)]

def stalls_from_arrivals(arrivals, threshold_ms=STALL_THRESHOLD_MS):
    """Every inter-token gap strictly `> threshold_ms`, in chronological (arrival) order."""
    events = []
    for i in range(len(arrivals) - 1):
        duration_ms = (arrivals[i + 1] - arrivals[i]) * 1000.0
        if duration_ms > threshold_ms:
            events.append({"timestamp": arrivals[i + 1], "token_index": i + 1, "duration_ms": duration_ms})
    return events

def stall_summary(events, threshold_ms=STALL_THRESHOLD_MS):
    durations = [e["duration_ms"] for e in events]
    return {"threshold_ms": threshold_ms, "count": len(events), "max_ms": max(durations) if durations else 0.0,
            "p95_ms": p95_ms(durations), "events": list(events)}

def stats(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return {"n": 0, "median": 0.0, "min": 0.0, "max": 0.0}
    return {"n": len(xs), "median": statistics.median(xs), "min": min(xs), "max": max(xs)}

def stream_stats(t0, arrivals):
    """TTFT, steady-state decode tok/s (first to last token) and wall time of one stream."""
    n = len(arrivals)
    ttft_ms = (arrivals[0] - t0) * 1000.0 if n else None
    decode_s = arrivals[-1] - arrivals[0] if n >= 2 else 0.0
    tok_s = (n - 1) / decode_s if n >= 2 and decode_s > 0 else None
    return {"tokens": n, "ttft_ms": ttft_ms, "decode_s": decode_s, "decode_tok_s": tok_s,
            "wall_s": arrivals[-1] - t0 if n else None}

# --- HTTP / streaming -------------------------------------------------------------------------

def http_json(port, path, body=None, timeout=120):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        if body is None:
            conn.request("GET", path)
        else:
            conn.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
        resp = conn.getresponse()
        return resp.status, resp.read().decode("utf-8", "replace")
    finally:
        conn.close()

def token_count(port, model, text):
    status, data = http_json(port, "/tokenize", {"model": model, "content": text})
    if status != 200:
        raise RuntimeError(f"/tokenize failed ({status}): {data[:300]}")
    return len(json.loads(data)["tokens"])

def calibrate_prompt(port, model, target_tokens, unit=PROMPT_UNIT):
    """Smallest repeat count of `unit` whose tokenised text reaches `target_tokens`."""
    one = token_count(port, model, unit)
    if one <= 0:
        raise RuntimeError("tokenizer produced no tokens for the prompt unit")
    lo, hi = 1, max(1, (target_tokens + one - 1) // one)
    while token_count(port, model, unit * hi) < target_tokens:
        lo, hi = hi, hi * 2
    while lo < hi:
        mid = (lo + hi) // 2
        if token_count(port, model, unit * mid) >= target_tokens:
            hi = mid
        else:
            lo = mid + 1
    text = unit * lo
    return text, token_count(port, model, text)

def usage_fields(usage):
    details = usage.get("prompt_tokens_details") or {}
    out = {}
    for key, val in (("prompt_tokens", usage.get("prompt_tokens")),
                     ("completion_tokens", usage.get("completion_tokens")),
                     ("cached_tokens", details.get("cached_tokens"))):
        if val is not None:
            out[key] = val
    return out

def stream_completion(port, body, timeout=600):
    """POST `/v1/completions` with stream=true. Returns `(t0, arrivals, usage)` where `arrivals`
    holds one `time.time()` per non-empty text delta, in arrival order."""
    t0 = time.time()
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    arrivals, usage = [], {}
    try:
        conn.request("POST", "/v1/completions", json.dumps(body),
                     {"Content-Type": "application/json", "Accept": "text/event-stream"})
        resp = conn.getresponse()
        if resp.status != 200:
            raise RuntimeError(f"/v1/completions failed ({resp.status}): {resp.read().decode('utf-8', 'replace')[:500]}")
        for raw in resp:
            now = time.time()
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                obj = json.loads(payload)
            except json.JSONDecodeError:
                continue
            if "error" in obj:
                raise RuntimeError(f"/v1/completions error: {obj['error']}")
            if isinstance(obj.get("usage"), dict):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices and choices[0].get("text"):
                arrivals.append(now)
    finally:
        conn.close()
    return t0, arrivals, usage

def small_body(model, prompt, tokens):
    return {"model": model, "prompt": prompt, "max_tokens": tokens, "temperature": 0, "stream": True,
            "cache_prompt": False, "stream_options": {"include_usage": True}}

def large_body(model, prompt):
    return {"model": model, "prompt": prompt, "max_tokens": 1, "temperature": 0, "stream": True,
            "cache_prompt": False, "stream_options": {"include_usage": True}}

def run_solo_small(port, body, timeout=600):
    t0, arrivals, usage = stream_completion(port, body, timeout)
    st = stream_stats(t0, arrivals)
    out = {"tokens": st["tokens"], "ttft_ms": st["ttft_ms"], "decode_s": st["decode_s"],
           "decode_tok_s": st["decode_tok_s"]}
    out.update(usage_fields(usage))
    return out

def run_large_ttft(port, body, timeout=600):
    t0, arrivals, usage = stream_completion(port, body, timeout)
    if not arrivals:
        raise RuntimeError("large-model stream returned no token")
    out = {"ttft_ms": (arrivals[0] - t0) * 1000.0, "tokens": len(arrivals)}
    out.update(usage_fields(usage))
    return out

def run_contended(port, small_req, large_req, delay_s=OVERLAP_DELAY_S, timeout=600,
                  threshold_ms=STALL_THRESHOLD_MS):
    """Start the large-model 4k request, then the small-model decode while it is in flight;
    record the small decode's inter-token stalls in arrival order and both TTFTs."""
    box = {}

    def large():
        try:
            box["large"] = stream_completion(port, large_req, timeout)
        except BaseException as exc:  # re-raised on the calling thread after join
            box["large_error"] = exc

    th = threading.Thread(target=large, daemon=True)
    th.start()
    time.sleep(delay_s)
    st0, s_arrivals, s_usage = stream_completion(port, small_req, timeout)
    th.join()
    if "large_error" in box:
        raise box["large_error"]
    if "large" not in box:
        raise RuntimeError("contended large-model request did not finish")
    lt0, l_arrivals, l_usage = box["large"]
    if not l_arrivals:
        raise RuntimeError("contended large-model stream returned no token")
    st = stream_stats(st0, s_arrivals)
    small = {"tokens": st["tokens"], "ttft_ms": st["ttft_ms"], "decode_s": st["decode_s"],
             "decode_tok_s": st["decode_tok_s"],
             "stalls": stall_summary(stalls_from_arrivals(s_arrivals, threshold_ms), threshold_ms)}
    small.update(usage_fields(s_usage))
    large_out = {"ttft_ms": (l_arrivals[0] - lt0) * 1000.0, "tokens": len(l_arrivals)}
    large_out.update(usage_fields(l_usage))
    return {"small": small, "large": large_out}

# --- router server process --------------------------------------------------------------------

def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]

def router_config(port, small_path, large_path, prefill_chunk, ctx_size):
    return {"host": "127.0.0.1", "port": port, "metrics": True, "defaults": {"ctx_size": ctx_size, "slots": 1},
            "models": [{"alias": "small", "path": small_path, "prefill_chunk": 512},
                       {"alias": "large", "path": large_path, "prefill_chunk": prefill_chunk}]}

def read_tail(path, lines=40):
    try:
        with open(path, "r", errors="replace") as f:
            return "".join(f.readlines()[-lines:]).rstrip()
    except OSError:
        return "(no server log)"

def wait_ready(port, proc, log_path, total_models, timeout_s=1800):
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc.poll() is not None:
            sys.exit(f"rustymetal serve exited with status {proc.returncode} before becoming ready:\n{read_tail(log_path)}")
        try:
            status, data = http_json(port, "/health", timeout=5)
            if status == 200:
                health = json.loads(data)
                if health.get("models_ready") == total_models and not health.get("models_unhealthy"):
                    return health
        except OSError:
            pass
        time.sleep(2)
    sys.exit(f"rustymetal serve did not become ready within {timeout_s} s:\n{read_tail(log_path)}")

def kill_server(proc):
    if proc is None or proc.poll() is not None:
        return
    with contextlib.suppress(ProcessLookupError):
        os.killpg(proc.pid, signal.SIGTERM)
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()

class RouterServer:
    """`rustymetal serve --models-config` in its own process group, ready before `__enter__` returns."""

    def __init__(self, binary, cfg, port, workdir):
        self.binary, self.cfg, self.port, self.workdir = binary, cfg, port, workdir
        self.proc, self.log = None, None

    def __enter__(self):
        cfg_path = os.path.join(self.workdir, "models.json")
        with open(cfg_path, "w") as f:
            json.dump(self.cfg, f, indent=1)
        self.log_path = os.path.join(self.workdir, "serve.log")
        self.log = open(self.log_path, "w")
        self.proc = subprocess.Popen([self.binary, "serve", "--models-config", cfg_path],
                                     stdout=self.log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            wait_ready(self.port, self.proc, self.log_path, len(self.cfg["models"]))
        except BaseException:
            self.__exit__()
            raise
        return self

    def __exit__(self, *_):
        kill_server(self.proc)
        if self.log is not None:
            self.log.close()
            self.log = None

# --- benchmark phases -------------------------------------------------------------------------

def finalize_chunk(raw, large_prompt_tokens, threshold_ms=STALL_THRESHOLD_MS):
    solo, unc, cont = raw["solo_small_decode"], raw["uncontended_large_ttft"], raw["contended"]
    events = [ev for run in cont for ev in run["small"]["stalls"]["events"]]
    return {
        "prefill_chunk": raw["prefill_chunk"], "large_prompt_tokens": large_prompt_tokens,
        "solo_small_decode": {"decode_tok_s": stats([r["decode_tok_s"] for r in solo]), "runs": solo},
        "uncontended_large_ttft": {"ttft_ms": stats([r["ttft_ms"] for r in unc]), "runs": unc},
        "contended": {"small_decode_tok_s": stats([r["small"]["decode_tok_s"] for r in cont]),
                      "large_ttft_ms": stats([r["large"]["ttft_ms"] for r in cont]),
                      "stalls": stall_summary(events, threshold_ms), "runs": cont},
    }

def measure_chunk(binary, small_path, large_path, chunk, opts, tmpdir):
    port = free_port()
    ctx_size = max(8192, opts["prompt_tokens"] + 1024)
    cfg = router_config(port, small_path, large_path, chunk, ctx_size)
    raw = {"prefill_chunk": chunk, "solo_small_decode": [], "uncontended_large_ttft": [], "contended": []}
    timeout, threshold_ms = opts["timeout"], opts["threshold_ms"]
    with RouterServer(binary, cfg, port, tmpdir):
        large_prompt, large_tokens = calibrate_prompt(port, "large", opts["prompt_tokens"])
        s_req = small_body("small", SMALL_PROMPT, opts["tokens"])
        l_req = large_body("large", large_prompt)
        # one warm-up per model, discarded (GPU pipelines, first-touch allocations)
        stream_completion(port, small_body("small", SMALL_PROMPT, 8), timeout)
        stream_completion(port, l_req, timeout)
        for _ in range(opts["repeats"]):
            raw["solo_small_decode"].append(run_solo_small(port, s_req, timeout))
            raw["uncontended_large_ttft"].append(run_large_ttft(port, l_req, timeout))
            raw["contended"].append(run_contended(port, s_req, l_req, OVERLAP_DELAY_S, timeout, threshold_ms))
    return finalize_chunk(raw, large_tokens, threshold_ms)

# --- result document --------------------------------------------------------------------------

def assemble_result(machine, binary, config, chunks, idle, branch=None, dirty=None):
    return {
        "schema": SCHEMA, "commit": machine["commit"], "branch": branch if branch is not None else "",
        "dirty": list(dirty or []), "cpu": machine["cpu"], "memory_bytes": machine["memory_bytes"],
        "macos": machine["macos"], "date": time.strftime("%F %T"), "load1": idle.get("load1"),
        "idle_check_skipped": bool(idle.get("skipped")),
        "binary": {"path": binary["path"], "commit": binary["commit"], "built": bool(binary.get("built", False))},
        "config": config, "chunks": chunks,
    }

def _is_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)

def _validate_stall_summary(st, where, problems):
    if not isinstance(st, dict):
        problems.append(f"{where} must be an object")
        return
    threshold = st.get("threshold_ms")
    if not _is_number(threshold):
        problems.append(f"{where}.threshold_ms must be a number")
    for key in ("count",):
        if not isinstance(st.get(key), int) or isinstance(st.get(key), bool):
            problems.append(f"{where}.{key} must be int")
    for key in ("max_ms", "p95_ms"):
        if not _is_number(st.get(key)):
            problems.append(f"{where}.{key} must be a number")
    events = st.get("events")
    if not isinstance(events, list):
        problems.append(f"{where}.events must be a list")
        return
    if isinstance(st.get("count"), int) and st["count"] != len(events):
        problems.append(f"{where}.count must equal len(events)")
    last_ts, durations = None, []
    for j, ev in enumerate(events):
        ew = f"{where}.events[{j}]"
        if not isinstance(ev, dict):
            problems.append(f"{ew} must be an object")
            continue
        for key in ("timestamp", "duration_ms"):
            if not _is_number(ev.get(key)):
                problems.append(f"{ew}.{key} must be a number")
        if not isinstance(ev.get("token_index"), int) or isinstance(ev.get("token_index"), bool):
            problems.append(f"{ew}.token_index must be int")
        if _is_number(ev.get("duration_ms")):
            durations.append(ev["duration_ms"])
            if _is_number(threshold) and not ev["duration_ms"] > threshold:
                problems.append(f"{ew}.duration_ms must be strictly greater than threshold_ms")
        if _is_number(ev.get("timestamp")):
            if last_ts is not None and ev["timestamp"] < last_ts:
                problems.append(f"{ew} is out of chronological order")
            last_ts = ev["timestamp"]
    if durations and _is_number(st.get("max_ms")) and st["max_ms"] != max(durations):
        problems.append(f"{where}.max_ms must equal the largest event duration")
    if durations and _is_number(st.get("p95_ms")) and st["p95_ms"] != p95_ms(durations):
        problems.append(f"{where}.p95_ms must equal nearest-rank p95 of event durations")

def validate_result(doc):
    """Return a list of schema problems; empty when `doc` is a valid rustymetal-router-contention-v1."""
    problems = []

    def need(obj, key, types, where):
        if key not in obj:
            problems.append(f"{where}.{key} missing")
            return None
        val = obj[key]
        # `bool` is an `int` subclass in Python; no schema field accepts a boolean
        if not isinstance(val, types) or isinstance(val, bool):
            problems.append(f"{where}.{key} has the wrong type")
            return None
        return val

    if not isinstance(doc, dict):
        return ["document must be an object"]
    if doc.get("schema") != SCHEMA:
        problems.append(f"$.schema must be {SCHEMA!r}")
    for key in ("commit", "cpu", "macos", "date"):
        need(doc, key, str, "$")
    need(doc, "memory_bytes", int, "$")
    binary = need(doc, "binary", dict, "$")
    if isinstance(binary, dict):
        need(binary, "path", str, "$.binary")
        need(binary, "commit", str, "$.binary")
    config = need(doc, "config", dict, "$")
    if isinstance(config, dict):
        need(config, "chunks", list, "$.config")
        need(config, "repeats", int, "$.config")
        need(config, "stall_threshold_ms", (int, float), "$.config")
    chunks = need(doc, "chunks", list, "$")
    if isinstance(chunks, list):
        if not chunks:
            problems.append("$.chunks must not be empty")
        for i, ch in enumerate(chunks):
            where = f"$.chunks[{i}]"
            if not isinstance(ch, dict):
                problems.append(f"{where} must be an object")
                continue
            need(ch, "prefill_chunk", int, where)
            for phase in ("solo_small_decode", "uncontended_large_ttft"):
                ph = need(ch, phase, dict, where)
                if isinstance(ph, dict):
                    need(ph, "runs", list, f"{where}.{phase}")
            cont = need(ch, "contended", dict, where)
            if isinstance(cont, dict):
                st = need(cont, "stalls", dict, f"{where}.contended")
                if isinstance(st, dict):
                    _validate_stall_summary(st, f"{where}.contended.stalls", problems)
                runs = need(cont, "runs", list, f"{where}.contended")
                if isinstance(runs, list):
                    for j, run in enumerate(runs):
                        rw = f"{where}.contended.runs[{j}]"
                        if not isinstance(run, dict):
                            problems.append(f"{rw} must be an object")
                            continue
                        small = need(run, "small", dict, rw)
                        if isinstance(small, dict) and isinstance(small.get("stalls"), dict):
                            _validate_stall_summary(small["stalls"], f"{rw}.small.stalls", problems)
                        large = need(run, "large", dict, rw)
                        if isinstance(large, dict):
                            need(large, "ttft_ms", (int, float), f"{rw}.large")
    return problems

# --- CLI --------------------------------------------------------------------------------------

VALUE_OPTS = {
    "--out": "out", "--bin": "bin", "--small-model": "small_model", "--large-model": "large_model",
    "--chunks": "chunks", "--repeats": "repeats", "--tokens": "tokens", "--prompt-tokens": "prompt_tokens",
    "--threshold-ms": "threshold_ms", "--timeout": "timeout",
}

def parse_args(argv):
    opts = {
        "out": "bench-router-contention.json", "bin": None, "allow_dirty": False, "skip_idle_check": False,
        "small_model": DEFAULT_SMALL, "large_model": DEFAULT_LARGE, "chunks": ",".join(map(str, CHUNKS)),
        "repeats": str(REPEATS), "tokens": str(SMALL_TOKENS), "prompt_tokens": str(LARGE_PROMPT_TOKENS),
        "threshold_ms": str(STALL_THRESHOLD_MS), "timeout": "600",
    }
    i = 0
    while i < len(argv):
        a = argv[i]
        if a in ("-h", "--help"):
            sys.exit(__doc__)
        elif a == "--allow-dirty":
            opts["allow_dirty"] = True
        elif a == "--skip-idle-check":
            opts["skip_idle_check"] = True
        elif a in VALUE_OPTS:
            if i + 1 >= len(argv):
                sys.exit(f"{a} needs a value")
            opts[VALUE_OPTS[a]] = argv[i + 1]
            i += 1
        else:
            sys.exit(f"unknown option: {a}\n{__doc__}")
        i += 1
    try:
        opts["chunks"] = [int(x) for x in opts["chunks"].split(",") if x.strip()]
        for key in ("repeats", "tokens", "prompt_tokens"):
            opts[key] = int(opts[key])
        for key in ("threshold_ms", "timeout"):
            opts[key] = float(opts[key])
    except ValueError as exc:
        sys.exit(f"invalid numeric option value: {exc}")
    if not opts["chunks"] or any(c <= 0 for c in opts["chunks"]):
        sys.exit("--chunks must be a non-empty list of positive integers")
    if opts["repeats"] <= 0 or opts["tokens"] <= 0 or opts["prompt_tokens"] <= 0:
        sys.exit("--repeats, --tokens and --prompt-tokens must be positive")
    if not all(math.isfinite(opts[k]) and opts[k] > 0 for k in ("threshold_ms", "timeout")):
        sys.exit("--threshold-ms and --timeout must be finite positive numbers")
    return opts

def print_summary(doc):
    for ch in doc["chunks"]:
        c = ch["contended"]
        st = c["stalls"]
        print(f"prefill_chunk {ch['prefill_chunk']}: solo small decode {ch['solo_small_decode']['decode_tok_s']['median']:.1f} tok/s, "
              f"uncontended large 4k TTFT {ch['uncontended_large_ttft']['ttft_ms']['median']:.0f} ms, "
              f"contended large 4k TTFT {c['large_ttft_ms']['median']:.0f} ms, "
              f"contended small decode {c['small_decode_tok_s']['median']:.1f} tok/s, "
              f"stalls > {st['threshold_ms']:.1f} ms: {st['count']} "
              f"(max {st['max_ms']:.1f} ms, p95 {st['p95_ms']:.1f} ms)", flush=True)

def main(argv=None):
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    opts = parse_args(sys.argv[1:] if argv is None else argv)
    head = git_head(ROOT)
    dirty = require_clean_tree(ROOT, allow_dirty=opts["allow_dirty"])
    idle = require_idle(skip=opts["skip_idle_check"])
    small_path, large_path = model_path(opts["small_model"]), model_path(opts["large_model"])
    for label, path in (("small", small_path), ("large", large_path)):
        if not os.path.exists(path):
            sys.exit(f"{label} model not found: {path}")
    binary = ensure_binary(ROOT, head, opts["bin"], dirty=dirty)
    machine = machine_info(head)
    tmpdir = tempfile.mkdtemp(prefix="router-contention-")
    chunks = []
    try:
        for chunk in opts["chunks"]:
            print(f"== large-model prefill_chunk {chunk} ({opts['repeats']} repeats) ==", flush=True)
            chunks.append(measure_chunk(binary["path"], small_path, large_path, chunk, opts, tmpdir))
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
    config = {
        "small_model": small_path, "large_model": large_path, "small_alias": "small", "large_alias": "large",
        "chunks": opts["chunks"], "repeats": opts["repeats"], "small_tokens": opts["tokens"],
        "large_prompt_tokens": opts["prompt_tokens"], "stall_threshold_ms": opts["threshold_ms"],
    }
    doc = assemble_result(machine, binary, config, chunks, idle, branch=git_branch(ROOT), dirty=dirty)
    problems = validate_result(doc)
    if problems:
        sys.exit("internal error: result failed schema validation: " + "; ".join(problems))
    with open(opts["out"], "w") as f:
        json.dump(doc, f, indent=1)
    print_summary(doc)
    print(f"wrote {opts['out']}")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
    except OSError as exc:
        if exc.errno is not None and exc.errno != errno.EINTR:
            raise
        sys.exit(130)
