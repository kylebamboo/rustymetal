#!/usr/bin/env python3
"""Repeatable rustymetal vs llama.cpp benchmark matrix (docs/PERFORMANCE_MATRIX.md). Python stdlib only.

  scripts/bench_matrix.py rx    <model> [--kv-dtype auto] [--attn auto] [--commit REV] [--reps 3] [--out DIR]   # examples/bench_matrix
  scripts/bench_matrix.py llama <model> [--reps 3] [--out DIR]                     # llama-bench
  scripts/bench_matrix.py table [--out DIR] [--after DIR2]                         # markdown from the JSON
  scripts/bench_matrix.py spec  <model> [--out DIR]                                # serve n-gram on/off

Both engines also take `--prefill 512` / `--decode 64,8192` to shorten the matrix (tables and ratios show only the lengths that ran).
<model> is a key of MODELS or a .gguf path (the first shard of a split file). Both engines run the
same lengths: prefill at 512 and 4096 tokens, decode of 256 greedy tokens after 64, 8192 and 32768
tokens of context, attention `auto` (flash on models that support it, exact otherwise — Qwen4's sparse
attention refuses flash), K/V `auto` (f16 under f32 activations, the activation dtype for 16-bit models).
Environment: LLAMA_BENCH (llama-bench binary),
RUSTYMETAL_BIN (target/release/examples/bench_matrix), BENCH_LOCK_DIR (required for a model above
10 GB: the mkdir lock directory shared with every other big-model job on the machine, for example
/tmp/bigmem.lock; it is held for each batch and only ever removed by its owner, a stale one is reported,
never broken), BENCH_MARGIN_GB (free-memory margin
over the model size, default 15), BENCH_GAP_S (pause before each lock attempt, default 60). A batch refuses to start while another GPU process is busy.
"""
import json, os, re, shutil, signal, socket, statistics, subprocess, sys, threading, time, urllib.request

PREFILL, DECODE, STEPS = [512, 4096], [64, 8192, 32768], 256
HOME = os.path.expanduser("~/models")
MODELS = {
    "qwen3-8b": "Qwen3-8B-GGUF/Qwen3-8B-Q4_K_M.gguf",
    "muse15": "Muse-Glimmer-1.5-30B-GGUF/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
    "muse15-q6k": "Muse-Glimmer-1.5-30B-Q6K-GGUF/Muse-Glimmer-1.5-30B-Q6_K.gguf",
    "gemma4-26b": "Gemma-4-GGUF/gemma-4-26B-A4B-it-Q4_0.gguf",
    "glm47-flash": "GLM-4.7-Flash-GGUF/GLM-4.7-Flash-UD-Q4_K_XL.gguf",
    "inkling2-mini": "Inkling-2-Mini-GGUF/Inkling-2-Mini-Q8_0.gguf",
    "qwen4": "qwen4/UD-Q6_K_XL/Qwen4-35B-A3B-abliterated-UD-Q6_K_XL-00001-of-00002.gguf",
    "mistral-small4": "Mistral-Small-4-GGUF/mistralai_Mistral-Small-4-119B-2603-Q4_K_M-00001-of-00002.gguf",
}
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RX = os.environ.get("RUSTYMETAL_BIN", os.path.join(ROOT, "target/release/examples/bench_matrix"))
LLAMA = os.environ.get("LLAMA_BENCH", "llama-bench")
LOCK = os.environ.get("BENCH_LOCK_DIR")
GAP = float(os.environ.get("BENCH_GAP_S", "60"))  # seconds to wait before taking the lock
MARGIN = float(os.environ.get("BENCH_MARGIN_GB", "15"))


def key_of(m):
    """The result file name of a model: its MODELS key, or the file stem of a .gguf path without a
    split-file `-00001-of-0000N` suffix and without characters unsafe in a file name."""
    if m in MODELS:
        return m
    stem = re.sub(r"-\d{5}-of-\d{5}$", "", os.path.basename(m)[: -len(".gguf")] if m.endswith(".gguf") else os.path.basename(m))
    return re.sub(r"[^A-Za-z0-9._-]", "_", stem)


def path_of(m):
    p = MODELS.get(m)
    return os.path.join(HOME, p) if p else os.path.expanduser(m)


def size_gb(p):
    m = re.match(r"(.*)-00001-of-(\d+)\.gguf$", p)
    files = [p] if not m else [f"{m[1]}-{i:05d}-of-{m[2]}.gguf" for i in range(1, int(m[2]) + 1)]
    return sum(os.path.getsize(f) for f in files) / 1e9


def avail_gb():
    out = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    page = re.search(r"page size of (\d+)", out)
    counts = [re.search(rf"Pages {k}:\s+(\d+)", out) for k in ("free", "inactive", "speculative")]
    if not page or not all(counts):
        sys.exit("cannot parse `vm_stat` (page size or the free/inactive/speculative page counts): its format changed")
    return sum(int(c[1]) for c in counts) * int(page[1]) / 1e9


def busy():
    """Other model processes burning CPU/GPU (idle resident servers do not count)."""
    out = subprocess.run(["ps", "-Ao", "pid=,pcpu=,command="], capture_output=True, text=True).stdout
    hits = []
    for line in out.splitlines():
        pid, cpu, cmd = line.split(None, 2)
        if int(pid) == os.getpid() or re.search(r"bench_matrix\.py|grep|rustc|cargo", cmd):
            continue
        if re.search(r"llama-|examples/|rustymetal |mlx_lm", cmd) and float(cpu) > 10:
            hits.append(line.strip()[:120])
    return hits


class Batch:
    """The lock (for big models), the memory check and the idle check around one batch of runs."""

    def __init__(self, tag, gb):
        self.tag, self.gb, self.locked, self.owner = tag, gb, False, None
        if gb > 10 and not LOCK:
            sys.exit("BENCH_LOCK_DIR is not set: a model above 10 GB needs the lock directory shared with the other big-model jobs")

    def take(self):
        """mkdir the lock; False if another job holds it (its owner file is reported now and then)."""
        try:
            os.mkdir(LOCK)
        except FileExistsError:
            if time.time() - getattr(self, "told", 0) > 300:
                self.told = time.time()
                try:
                    held = open(os.path.join(LOCK, "owner")).read().strip()
                except OSError:
                    held = "no owner file"
                age = (time.time() - os.path.getmtime(LOCK)) / 60 if os.path.exists(LOCK) else 0
                print(f"lock held ({held}; {age:.0f} min old); waiting, never breaking it", flush=True)
            return False
        self.locked = True
        self.owner = f"bl-bench {self.tag} pid {os.getpid()} {time.strftime('%F %T')}"
        with open(os.path.join(LOCK, "owner"), "w") as f:
            f.write(self.owner + "\n")
        return True

    def __enter__(self):
        try:
            if self.gb > 10:
                time.sleep(GAP)  # a gap between holds so that other waiters can take the lock
            while True:
                if self.gb > 10 and not self.take():
                    time.sleep(10)
                    continue
                if self.gb > 40 and swap_gb() > 10:
                    print(f"swap used {swap_gb():.0f} GB > 10 GB, retrying", flush=True)
                elif self.gb > 10 and avail_gb() < self.gb + MARGIN:
                    print(f"available {avail_gb():.0f} GB < {self.gb + MARGIN:.0f} GB, retrying", flush=True)
                elif busy():
                    print("another model process is busy:", busy(), flush=True)
                    self.release()
                    time.sleep(30)
                    continue
                else:
                    break
                self.release()
                time.sleep(60)
        except BaseException:
            self.release()
            raise
        self.t0 = time.time()
        return self

    def release(self):
        """Remove the lock only if it is still ours (its owner file says so)."""
        if not self.locked:
            return
        self.locked = False
        try:
            mine = open(os.path.join(LOCK, "owner")).read().strip() == self.owner
        except OSError:
            mine = False
        if mine:
            shutil.rmtree(LOCK, ignore_errors=True)
        else:
            print(f"lock {LOCK} is no longer ours (owner file differs); left in place", flush=True)

    def __exit__(self, *_):
        held = time.time() - self.t0
        self.release()
        print(f"[{self.tag}] batch took {held:.0f} s (lock {'held' if self.gb > 10 else 'not needed'})", flush=True)


def sysctl_bin():
    return shutil.which("sysctl") or "/usr/sbin/sysctl"


def swap_gb():
    out = subprocess.run([sysctl_bin(), "vm.swapusage"], capture_output=True, text=True).stdout
    m = re.search(r"used = ([\d.]+)([MG])", out)
    if not m:
        sys.exit(f"cannot parse `sysctl vm.swapusage` ({out.strip()!r}): its format changed")
    return float(m[1]) / (1e3 if m[2] == "M" else 1.0)


TIME_FOOTER = re.compile(r"^\s*\d+\.\d+\s+real\s+\d+\.\d+\s+user\s+\d+\.\d+\s+sys\s*$")


def error_text(stderr):
    """`stderr` without the `/usr/bin/time -l` stats footer, which macOS appends after the child's
    own stderr (the `real user sys` line followed by `count  resource` lines). Truncating raw
    stderr kept only that footer, hiding the process's own error message."""
    lines = stderr.splitlines()
    for i, line in enumerate(lines):
        if TIME_FOOTER.match(line):
            return "\n".join(lines[:i]).rstrip()
    return stderr.rstrip()


def timed(cmd):
    """Run under /usr/bin/time -l (in its own process group); return stdout and the peak memory
    footprint in GB. A run that pushes swap above `max(30 GB, baseline + 16 GB)` (a model too big
    for the free memory, without false-killing runs on hosts with pre-existing cold idle swap) is
    killed, and so is the whole group when this script is interrupted or exits."""
    start_swap = swap_gb()
    swap_limit = max(30.0, start_swap + 16.0)
    p = subprocess.Popen(["/usr/bin/time", "-l"] + cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                         start_new_session=True)
    out = []
    t = threading.Thread(target=lambda: out.extend(p.communicate()), daemon=True)
    t.start()
    try:
        while t.is_alive():
            t.join(10)
            if t.is_alive() and swap_gb() > swap_limit:
                kill_group(p)
                t.join()
                sys.exit(f"{cmd[0]} killed: swap above {swap_limit:.0f} GB (start {start_swap:.1f} GB)")
    finally:
        if p.poll() is None:
            kill_group(p)
            t.join(5)
    stdout, stderr = out if len(out) == 2 else ("", "")
    m = re.search(r"(\d+)\s+peak memory footprint", stderr)
    if p.returncode:
        sys.exit(f"{cmd[0]} failed ({p.returncode}):\n{error_text(stderr)[-1500:]}")
    return stdout, int(m[1]) / 1e9 if m else None


def kill_group(p):
    try:
        os.killpg(p.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def summary(xs):
    return {"median": statistics.median(xs), "min": min(xs), "max": max(xs), "n": len(xs), "runs": xs}


def save(out, name, engine, d):
    os.makedirs(out, exist_ok=True)
    d.update(machine=machine(d.pop("commit", None)))
    with open(os.path.join(out, f"{name}.{engine}.json"), "w") as f:
        json.dump(d, f, indent=1)


def commit_of(binary):
    """Short commit of the checkout holding the benchmarked binary (`+dirty` if it has changes); the
    binary is the thing measured, not the checkout this script runs from."""
    d = os.path.dirname(os.path.abspath(binary))
    sh = lambda *c: subprocess.run(["git", "-C", d, *c], capture_output=True, text=True).stdout.strip()
    rev = sh("rev-parse", "--short", "HEAD")
    return (rev + ("+dirty" if sh("status", "--porcelain", "--untracked-files=no") else "")) if rev else "unknown"


def machine(commit=None):
    sh = lambda *c: subprocess.run(c, capture_output=True, text=True).stdout.strip()
    return {"chip": sh(sysctl_bin(), "-n", "machdep.cpu.brand_string"), "os": sh("sw_vers", "-productVersion"),
            "date": time.strftime("%F %T"), "loadavg": os.getloadavg()[0], "rustymetal": commit or commit_of(RX)}


def rx_key(kv):
    """Result-file engine key of a rustymetal run: `rx` for the default `f16` and for `auto` (the
    one rustymetal row per model; the resolved dtype is recorded in the JSON), else `rx-<kv>`."""
    return "rx" if kv in ("f16", "auto") else "rx-" + kv


def result_fields(line):
    """The `key=value` fields of one `RESULT ...` line of the benchmark binary, or None."""
    return dict(t.split("=") for t in line.split()[1:]) if line.startswith("RESULT") else None


def resolved_fields(kv):
    """The resolved dtype/attention fields recorded from a `RESULT kind=load` line."""
    d = {}
    if "kv_dtype" in kv:
        d["kv_dtype_resolved"] = kv["kv_dtype"]
    if "attn" in kv:
        d["attn_resolved"] = kv["attn"]
    return d


def cmd_rx(model, reps, kv, out, attn="auto", commit=None):
    p, name = path_of(model), key_of(model)
    argv = [RX, p, "--prefill", ",".join(map(str, PREFILL)), "--decode", ",".join(map(str, DECODE)),
            "--steps", str(STEPS), "--reps", str(reps), "--attn", attn, "--kv-dtype", kv]
    with Batch(f"{name} rustymetal", size_gb(p)):
        stdout, foot = timed(argv)
    res = {"pp": {}, "tg": {}, "pp_at_depth": {}, "first_step_ms": {}, "first_step_peak_gb": {}}
    for line in stdout.splitlines():
        kv_ = result_fields(line)
        if not kv_:
            continue
        if kv_["kind"] == "load":
            res["load_s"] = float(kv_["secs"])
            res.update(resolved_fields(kv_))
        elif kv_["kind"] in ("pp", "tg"):
            res[kv_["kind"]].setdefault(kv_["ctx"], []).append(float(kv_["tps"]))
            if kv_["kind"] == "tg":
                res["pp_at_depth"].setdefault(kv_["ctx"], []).append(float(kv_["pp_tps"]))
                for key in ("first_step_ms", "first_step_peak_gb"):
                    if key in kv_:
                        res[key].setdefault(kv_["ctx"], []).append(float(kv_[key]))
        elif kv_["kind"] == "peak":
            res["peak_live_gb"], res["weights_gb"] = float(kv_["live_gb"]), float(kv_["weights_gb"])
    for k in ("pp", "tg", "pp_at_depth", "first_step_ms", "first_step_peak_gb"):
        res[k] = {c: summary(v) for c, v in res[k].items()}
    res.update(footprint_gb=foot, argv=argv[1:], attn=attn, kv=kv, size_gb=size_gb(p), commit=commit)
    save(out, name, rx_key(kv), res)
    print(json.dumps({k: res[k] for k in ("load_s", "footprint_gb")}), {k: {c: round(v["median"], 1) for c, v in res[k].items()} for k in ("pp", "tg")})


def llama_json(argv):
    stdout, foot = timed(argv + ["-o", "json"])
    return json.loads(stdout[stdout.index("["):]), foot


def cmd_llama(model, reps, out):
    p, name = path_of(model), key_of(model)
    base = [LLAMA, "-m", p, "-r", str(reps), "-fa", "1", "-ctk", "f16", "-ctv", "f16", "-ngl", "99"]
    res = {"pp": {}, "pp_ub2048": {}, "tg": {}, "argv": base[1:]}
    with Batch(f"{name} llama.cpp", size_gb(p)):
        t = time.time()
        _, foot = llama_json(base + ["-p", "1", "-n", "0", "-r", "1"])
        res["load_s"] = time.time() - t  # wall of a 1-token run: load plus one-time set-up
        res["footprint_gb"] = foot
        rows, f2 = llama_json(base + ["-p", ",".join(map(str, PREFILL)), "-n", "0"])
        rows2, _ = llama_json(base + ["-ub", "2048", "-p", ",".join(map(str, PREFILL)), "-n", "0"])
        rows3, f3 = llama_json(base + ["-p", "0", "-n", str(STEPS), "-d", ",".join(map(str, DECODE))])
    res["footprint_gb"] = max(foot or 0, f2 or 0, f3 or 0)
    for r in rows:
        res["pp"][str(r["n_prompt"])] = summary(r["samples_ts"])
    for r in rows2:
        res["pp_ub2048"][str(r["n_prompt"])] = summary(r["samples_ts"])
    for r in rows3:
        res["tg"][str(r["n_depth"])] = summary(r["samples_ts"])
    res["build"] = rows[0].get("build_commit")
    res["commit"] = commit_of(LLAMA) if os.path.sep in LLAMA else None
    save(out, name, "llama", res)
    print({k: {c: round(v["median"], 1) for c, v in res[k].items()} for k in ("pp", "pp_ub2048", "tg")}, res["footprint_gb"])


def load_all(out):
    d = {}
    for f in sorted(os.listdir(out)):
        if f.endswith(".json") and ".spec" not in f:
            n, eng = f[:-5].rsplit(".", 1)
            d.setdefault(n, {})[eng] = json.load(open(os.path.join(out, f)))
    return d


def best_llama(ll):
    """llama.cpp with, per prefill length, the faster of `-ub 512` and `-ub 2048` (marked `ub2048`)."""
    if not ll:
        return None, set()
    best, marked = dict(ll, pp=dict(ll["pp"])), set()
    for c, v in ll.get("pp_ub2048", {}).items():
        if c in best["pp"] and v["median"] > best["pp"][c]["median"]:
            best["pp"][c] = v
            marked.add(c)
    return best, marked


def cmd_table(out, after=None):
    """Markdown rows per model: rustymetal, llama.cpp and the ratio; with `after` (a results directory
    of a later build) also its rows and its ratio against llama.cpp. The llama.cpp prefill cells are
    the faster of its two batch sizes (`*` marks `-ub 2048`), so every ratio is the printed quotient."""
    d, aft = load_all(out), (load_all(after) if after else {})
    cols = [("pp", c) for c in map(str, PREFILL)] + [("tg", c) for c in map(str, DECODE)]
    print("| model | metric | " + " | ".join(f"{'pp' if k == 'pp' else 'tg@'}{c}" for k, c in cols) + " | load s (see note) | footprint GB |")
    print("|---|---|" + "---|" * (len(cols) + 2))
    cell = lambda e, k, c: e[k][c] if e and c in e[k] else None
    fmt = lambda s, star="": "-" if not s else f"{s['median']:.1f}{star} ({s['min']:.1f}-{s['max']:.1f})"
    for n, e in d.items():
        ll, marked = best_llama(e.get("llama"))
        ra = aft.get(n, {}).get("rx")
        for label, eng in (("rustymetal", e.get("rx")), ("rustymetal after", ra), ("llama.cpp", ll)):
            if eng:
                stars = [("*" if label == "llama.cpp" and k == "pp" and c in marked else "") for k, c in cols]
                print(f"| {n} | {label} | " + " | ".join(fmt(cell(eng, k, c), st) for (k, c), st in zip(cols, stars)) + f" | {eng.get('load_s', 0):.1f} | {eng.get('footprint_gb') or 0:.1f} |")
        for label, key in (("rustymetal first decode step ms", "first_step_ms"), ("rustymetal peak GB at the first step", "first_step_peak_gb")):
            for lab2, rx in (("", e.get("rx")), (" after", ra)):
                if rx and rx.get(key):
                    print(f"| {n} | {label}{lab2} | " + " | ".join(fmt(cell(rx, key, c)) if k == "tg" else "-" for k, c in cols) + " | | |")
        for label, rx in (("ratio", e.get("rx")), ("ratio after", ra)):
            if rx and ll:
                ratios = []
                for k, c in cols:
                    a, b = cell(rx, k, c), cell(ll, k, c)
                    ratios.append(f"{a['median'] / b['median']:.2f}" if a and b else "-")
                print(f"| {n} | **{label}** | " + " | ".join(ratios) + " | | |")
        if ra and e.get("rx"):
            print(f"| {n} | after / before | " + " | ".join(f"{cell(ra, k, c)['median'] / cell(e['rx'], k, c)['median']:.2f}" if cell(ra, k, c) and cell(e['rx'], k, c) else "-" for k, c in cols) + " | | |")


def spec_table(out):
    print("| model | prompt | n-gram off tok/s | n-gram on tok/s | on / off | drafted accepted (per request) |")
    print("|---|---|---|---|---|---|")
    for f in sorted(os.listdir(out)):
        if f.endswith(".spec.json"):
            d = json.load(open(os.path.join(out, f)))
            for kind in SPEC_PROMPTS:
                off, on = d[kind]["off"], d[kind]["on"]
                a, t = on["drafted_accepted"][0]
                print(f"| {f[:-10]} | {kind} | {off['median']:.1f} ({off['min']:.1f}-{off['max']:.1f}) | {on['median']:.1f} ({on['min']:.1f}-{on['max']:.1f}) | {on['median'] / off['median']:.2f} | {a:.0f} of {t:.0f} |")


SPEC_PROMPTS = {
    "repetitive": "The quick brown fox jumps over the lazy dog. " * 24 + "The quick brown fox",
    "normal": "Explain, step by step and in plain words, how a transformer language model turns a prompt into text.\n\n",
}


def metric(text, name):
    m = re.search(rf"^(?:rustymetal|llamacpp):{name}(?:\{{[^}}]*\}})?\s+(\S+)", text, re.M)
    return float(m[1]) if m else 0.0


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def cmd_spec(model, reps, out):
    """Greedy decode of 256 tokens through `rustymetal serve` with n-gram lookup off and on, on a
    repetitive and a normal prompt; tokens per second from the server's own metrics counters."""
    p, name, res, port = path_of(model), key_of(model), {}, free_port()
    get = lambda path: urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=600).read().decode()
    for mode, flag in (("off", "--no-spec-ngram"), ("on", "--spec-ngram")):
        with Batch(f"{name} serve ngram {mode}", size_gb(p)):
            srv = subprocess.Popen([os.path.join(ROOT, "target/release/rustymetal"), "serve", "-m", p, "-p", str(port), "-np", "1",
                                    "-c", "8192", "--attn", "flash", "--metrics", flag, "--no-mtp"],
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            try:
                for _ in range(600):
                    if srv.poll() is not None:
                        sys.exit(f"rustymetal serve exited with status {srv.returncode} before it became healthy")
                    try:
                        get("/health")
                        break
                    except OSError:
                        time.sleep(2)
                else:
                    sys.exit("rustymetal serve did not become healthy within 20 minutes")
                for kind, prompt in SPEC_PROMPTS.items():
                    runs, acc = [], []
                    for i in range(reps + 1):  # the first request warms the GPU and is dropped
                        before = get("/metrics")
                        body = json.dumps({"prompt": prompt, "max_tokens": STEPS, "temperature": 0}).encode()
                        urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/v1/completions", body,
                                               {"Content-Type": "application/json"}), timeout=600).read()
                        after = get("/metrics")
                        d = lambda n: metric(after, n) - metric(before, n)
                        if i:
                            runs.append(d("tokens_predicted_total") / max(d("tokens_predicted_seconds_total"), 1e-9))
                            acc.append((d("n_draft_accepted_total"), d("n_draft_total")))
                    res.setdefault(kind, {})[mode] = {**summary(runs), "drafted_accepted": acc}
            finally:
                srv.terminate()
                srv.wait()
    save(out, name, "spec", res)
    for kind, v in ((k, res[k]) for k in SPEC_PROMPTS):
        print(kind, {m: round(x["median"], 1) for m, x in v.items()}, {m: x["drafted_accepted"] for m, x in v.items()})


def main():
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))  # so a `kill` also runs the cleanup (lock, child group)
    a = sys.argv[1:]
    if not a or a[0] not in ("rx", "llama", "table", "spec"):
        sys.exit(__doc__)
    opt = lambda f, d: a[a.index(f) + 1] if f in a else d
    out, reps = opt("--out", "bench-results"), int(opt("--reps", "3"))
    global PREFILL, DECODE
    PREFILL = [int(x) for x in opt("--prefill", ",".join(map(str, PREFILL))).split(",")]
    DECODE = [int(x) for x in opt("--decode", ",".join(map(str, DECODE))).split(",")]
    if a[0] == "table":
        cmd_table(out, opt("--after", None))
        print()
        return spec_table(out)
    if len(a) < 2:
        sys.exit(__doc__)
    if a[0] == "rx":
        cmd_rx(a[1], reps, opt("--kv-dtype", "auto"), out, opt("--attn", "auto"), opt("--commit", None))
    elif a[0] == "llama":
        cmd_llama(a[1], reps, out)
    else:
        cmd_spec(a[1], reps, out)


if __name__ == "__main__":
    main()
