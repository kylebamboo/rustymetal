#!/usr/bin/env python3
"""Multi-connection `rustymetal serve` profile benchmark harness (Phase 1 Slice 2). Python stdlib only.

  scripts/bench_serve_profiles.py --model MODEL [OPTIONS]

Measures multi-connection serving profiles (`auto`, `interactive`, `code`, `desktop`, `team`, `batch`)
across four reproducible scenarios with strict SSE-delta latency, throughput, overlap, and Prometheus
telemetry attribution (`schema: "rustymetal-serve-profiles-v1"`):

  1. coding_swarm    — 4 streams sharing a calibrated common prefix; wave 2 fires on wave-1 decode progress.
  2. best_of_n       — 8 concurrent streams over a 100% shared trunk with fixed distinct seeds & temp > 0.
  3. desktop_coexist — 1 foreground interactive stream + 3 background prefill/decode waves triggered on
                       foreground decode progress (fresh slot pool + admission & overlap verification).
  4. batch_etl       — 8 concurrent workers sharing a rubric prefix + unique document payloads.

Guards:
- Clean git working tree required (exit 2, `--allow-dirty` overrides).
- Idle machine check (exit 2, `--skip-idle-check` overrides; excludes `bench_serve_profiles.py`).
- Independent `harness_sha` vs commit-stamped `--server-bin` / `--server-sha` validation (exit 2).
- Optional `--compare-llama-server` A/B mode using the identical SSE client contract.
- Optional `--require-radix-trunk-mma` gate requiring `radix_trunk_mma_dispatches_total > 0`.
"""
import errno
import json
import math
import os
import shutil
import signal
import sys
import tempfile
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import serve_bench_lib as lib  # noqa: E402


def _aggregate_streams(streams, wall_s):
    """Aggregate SSE-delta TTFT/ITL/stalls and authoritative `usage.completion_tokens` tok/s."""
    ttfts = [s["sse_delta_ttft_ms"] for s in streams]
    itls = [d for s in streams for d in s["sse_delta_itl_ms"]]
    comp_counts = [
        s["completion_tokens"]
        for s in streams
        if isinstance(s["completion_tokens"], int) and not isinstance(s["completion_tokens"], bool) and s["completion_tokens"] > 0
    ]
    has_usage = len(comp_counts) == len(streams) and len(streams) > 0
    total_output_tokens = sum(comp_counts) if has_usage else None
    agg_tok_s = (total_output_tokens / max(1e-9, wall_s)) if has_usage else None
    reuse_vals = [
        s["prompt_token_reuse_tokens"]
        for s in streams
        if isinstance(s["prompt_token_reuse_tokens"], int) and not isinstance(s["prompt_token_reuse_tokens"], bool)
    ]
    return {
        "streams": len(streams),
        "wall_s": wall_s,
        "output_tokens_source": "usage.completion_tokens" if has_usage else "unavailable",
        "total_output_tokens": total_output_tokens,
        "total_visible_deltas": sum(s["visible_deltas"] for s in streams),
        "aggregate_decode_tok_s": agg_tok_s,
        "sse_delta_ttft": lib.summarize_ms(ttfts),
        "sse_delta_itl": lib.summarize_ms(itls),
        "stalls": lib.stalls_summary_from_itl(itls),
        "prompt_token_reuse_tokens": sum(reuse_vals) if reuse_vals else None,
        "finish_reasons": [s["finish_reason"] for s in streams],
    }


def _merge_intervals(intervals):
    """Merge overlapping `(lo, hi)` intervals into disjoint sorted spans."""
    valid = sorted((lo, hi) for lo, hi in intervals if hi > lo)
    if not valid:
        return []
    merged = [valid[0]]
    for lo, hi in valid[1:]:
        prev_lo, prev_hi = merged[-1]
        if lo <= prev_hi:
            merged[-1] = (prev_lo, max(prev_hi, hi))
        else:
            merged.append((lo, hi))
    return merged


def _decode_interval(s):
    first, last = s.get("t_first_delta"), s.get("t_last_delta")
    if s.get("visible_deltas", 0) >= 2 and first is not None and last is not None and last > first:
        return (first, last)
    return None


def _compute_overlap_s(a_streams, b_streams):
    """Exact wall-clock intersection between per-stream decode intervals of A and active intervals of B."""
    if not a_streams or not b_streams:
        return 0.0
    ua = _merge_intervals([iv for s in a_streams if (iv := _decode_interval(s)) is not None])
    ub = _merge_intervals([(s["t_start"], s["t_end"]) for s in b_streams])
    total = 0.0
    for a_lo, a_hi in ua:
        for b_lo, b_hi in ub:
            if b_hi > a_lo and a_hi > b_lo:
                total += min(a_hi, b_hi) - max(a_lo, b_lo)
    return total


def _compute_concurrent_overlap_s(streams):
    """Exact wall-clock duration where >= 2 distinct streams are simultaneously active."""
    events = []
    for s in streams:
        lo, hi = s["t_start"], s["t_end"]
        if hi > lo:
            events.append((lo, 1))
            events.append((hi, -1))
    if len(events) < 4:
        return 0.0
    events.sort(key=lambda e: (e[0], e[1]))
    active = 0
    prev_t = events[0][0]
    total = 0.0
    for t, delta in events:
        if active >= 2 and t > prev_t:
            total += t - prev_t
        active += delta
        prev_t = t
    return total


def _run_concurrent(port, specs, timeout):
    """Run a list of `(body, on_visible_delta)` requests concurrently; fail closed on any error."""
    results = [None] * len(specs)
    errors = []

    def worker(idx, body, cb):
        try:
            results[idx] = lib.stream_completion(port, body, timeout=timeout, on_visible_delta=cb)
        except BaseException as exc:
            errors.append((idx, exc))

    threads = [
        threading.Thread(target=worker, args=(i, b, cb), daemon=True)
        for i, (b, cb) in enumerate(specs)
    ]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    if errors:
        idx, exc = errors[0]
        raise RuntimeError(f"stream[{idx}] failed: {exc}") from exc
    return results


def _base_req(prompt, max_tokens, temperature=0.0, seed=None, cache_prompt=True):
    body = {
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "cache_prompt": cache_prompt,
        "stream_options": {"include_usage": True},
    }
    if seed is not None:
        body["seed"] = seed
    return body


def run_coding_swarm(port, opts, pid=None, engine="rustymetal"):
    """4 streams sharing a common prefix; wave 2 launches strictly on wave-1 decode progress."""
    prefix_text, prefix_toks, cal = lib.calibrate_text(port, opts["prefix_tokens"])
    suffix_text, suffix_toks, _ = lib.calibrate_text(port, max(32, opts["prefix_tokens"] // 16))
    decode_tokens = opts["decode_tokens"]
    warmup_policy = "prefix_prime_1tok" if not opts["no_warmup"] else "disabled"
    if not opts["no_warmup"]:
        lib.stream_completion(port, _base_req(prefix_text, 1, 0.0, seed=1, cache_prompt=True), timeout=opts["timeout"])

    m_before = lib.fetch_metrics(port)
    trigger_deltas = opts["wave_trigger_deltas"]
    cond = threading.Condition()
    gate = {"progress_triggered": False, "leader_done": False}
    wave2_box = {"results": [], "error": None, "triggered_by_decode": False}

    def on_w1_delta(count, _ts):
        if count >= trigger_deltas:
            with cond:
                if not gate["progress_triggered"] and not gate["leader_done"]:
                    gate["progress_triggered"] = True
                    cond.notify_all()

    def wave2_runner():
        with cond:
            cond.wait_for(
                lambda: gate["progress_triggered"] or gate["leader_done"],
                timeout=min(30.0, opts["timeout"]),
            )
            triggered = gate["progress_triggered"]
        wave2_box["triggered_by_decode"] = triggered
        if not triggered:
            return
        specs = [
            (_base_req(f"{prefix_text}\n// tool output {i}\n{suffix_text}", decode_tokens, 0.0, seed=200 + i), None)
            for i in range(2)
        ]
        try:
            wave2_box["results"] = _run_concurrent(port, specs, opts["timeout"])
        except BaseException as exc:
            wave2_box["error"] = exc

    with lib.RssSampler(pid) as rss:
        t0 = time.monotonic()
        w2_thread = threading.Thread(target=wave2_runner, daemon=True)
        w2_thread.start()
        w1_specs = [
            (_base_req(f"{prefix_text}\n// agent {i}\n{suffix_text[:120]}", decode_tokens, 0.0, seed=100 + i), on_w1_delta if i == 0 else None)
            for i in range(2)
        ]
        try:
            w1 = _run_concurrent(port, w1_specs, opts["timeout"])
        finally:
            with cond:
                gate["leader_done"] = True
                cond.notify_all()
            w2_thread.join()
        wall_s = time.monotonic() - t0
    if wave2_box["error"] is not None:
        raise wave2_box["error"]
    w2 = wave2_box["results"] or []
    all_streams = w1 + w2
    m_after = lib.fetch_metrics(port)
    overlap_s = _compute_overlap_s(w1, w2)
    agg = _aggregate_streams(all_streams, wall_s)
    reuse = agg["prompt_token_reuse_tokens"]
    return {
        "scenario": "coding_swarm",
        "engine": engine,
        "warmup_policy": warmup_policy,
        "calibrated_common_prefix_tokens": prefix_toks,
        "calibrated_suffix_tokens": suffix_toks,
        "tokenized_calibration": cal,
        "wave2_triggered_by_decode": bool(wave2_box["triggered_by_decode"]),
        "overlap_s": overlap_s,
        "overlap_verified": overlap_s > 0.0,
        "shared_prefix_reuse_verified": (reuse is not None and reuse > 0) if not opts["no_warmup"] else None,
        "summary": agg,
        "server_metrics_delta": lib.metrics_delta(m_before, m_after, engine=engine),
        "sampled_process_rss_bytes": rss.summary(),
    }


def run_best_of_n(port, opts, pid=None, engine="rustymetal"):
    """N concurrent streams over 100% shared trunk with fixed distinct seeds and temperature > 0."""
    n = min(opts["best_of_n"], max(2, opts["slots"]))
    trunk_text, trunk_toks, cal = lib.calibrate_text(port, opts["prefix_tokens"])
    decode_tokens = opts["decode_tokens"]
    temp = opts["best_of_n_temp"]
    seeds = [1001 + i for i in range(n)]
    warmup_policy = "trunk_prime_1tok" if not opts["no_warmup"] else "disabled"
    if not opts["no_warmup"]:
        lib.stream_completion(port, _base_req(trunk_text, 1, 0.0, seed=1, cache_prompt=True), timeout=opts["timeout"])

    m_before = lib.fetch_metrics(port)
    with lib.RssSampler(pid) as rss:
        t0 = time.monotonic()
        specs = [(_base_req(trunk_text, decode_tokens, temp, seed=sd, cache_prompt=True), None) for sd in seeds]
        streams = _run_concurrent(port, specs, opts["timeout"])
        wall_s = time.monotonic() - t0
    m_after = lib.fetch_metrics(port)
    overlap_s = _compute_concurrent_overlap_s(streams)
    agg = _aggregate_streams(streams, wall_s)
    reuse = agg["prompt_token_reuse_tokens"]
    return {
        "scenario": "best_of_n",
        "engine": engine,
        "n_streams": n,
        "seeds": seeds,
        "temperature": temp,
        "warmup_policy": warmup_policy,
        "calibrated_common_prefix_tokens": trunk_toks,
        "tokenized_calibration": cal,
        "overlap_s": overlap_s,
        "overlap_verified": overlap_s > 0.0,
        "shared_prefix_reuse_verified": (reuse is not None and reuse > 0) if not opts["no_warmup"] else None,
        "summary": agg,
        "server_metrics_delta": lib.metrics_delta(m_before, m_after, engine=engine),
        "sampled_process_rss_bytes": rss.summary(),
    }


def _eval_fresh_slot_pool(slots):
    if slots is None:
        return None
    return isinstance(slots, list) and len(slots) > 0 and all(isinstance(s, dict) and s.get("is_processing") is False for s in slots)


def _eval_foreground_admitted(slots):
    if slots is None:
        return None
    return isinstance(slots, list) and len(slots) > 0 and any(isinstance(s, dict) and s.get("is_processing") is True for s in slots)


def run_desktop_coexist(port, opts, pid=None, engine="rustymetal"):
    """1 foreground interactive stream + 3 background waves fired strictly on foreground decode progress."""
    bg_text, bg_toks, cal = lib.calibrate_text(port, opts["bg_prompt_tokens"])
    fg_prompt = "Write a concise step-by-step explanation of how unified memory works on Apple Silicon.\n\n"
    fg_toks = lib.tokenize_count(port, fg_prompt) or len(fg_prompt.split())
    fg_decode = opts["fg_decode_tokens"]
    bg_count = min(3, max(1, opts["slots"] - 1))

    # Fresh slot pool verification before admitting foreground stream.
    fresh_pool = _eval_fresh_slot_pool(lib.fetch_json_opt(port, "/slots"))

    m_before = lib.fetch_metrics(port)
    trigger_deltas = opts["wave_trigger_deltas"]
    cond = threading.Condition()
    gate = {"progress_triggered": False, "leader_done": False}
    bg_box = {"results": [], "error": None, "slots_mid": None, "triggered_by_decode": False}

    def on_fg_delta(count, _ts):
        if count >= trigger_deltas:
            with cond:
                if not gate["progress_triggered"] and not gate["leader_done"]:
                    gate["progress_triggered"] = True
                    cond.notify_all()

    def bg_runner():
        with cond:
            cond.wait_for(
                lambda: gate["progress_triggered"] or gate["leader_done"],
                timeout=min(30.0, opts["timeout"]),
            )
            triggered = gate["progress_triggered"]
        bg_box["triggered_by_decode"] = triggered
        if not triggered:
            return
        bg_box["slots_mid"] = lib.fetch_json_opt(port, "/slots")
        specs = [
            (_base_req(f"[doc {i}]\n{bg_text}", 16, 0.0, seed=300 + i, cache_prompt=False), None)
            for i in range(bg_count)
        ]
        try:
            bg_box["results"] = _run_concurrent(port, specs, opts["timeout"])
        except BaseException as exc:
            bg_box["error"] = exc

    with lib.RssSampler(pid) as rss:
        t0 = time.monotonic()
        bg_thread = threading.Thread(target=bg_runner, daemon=True)
        bg_thread.start()
        try:
            fg = lib.stream_completion(
                port,
                _base_req(fg_prompt, fg_decode, 0.0, seed=42, cache_prompt=False),
                timeout=opts["timeout"],
                on_visible_delta=on_fg_delta,
            )
        finally:
            with cond:
                gate["leader_done"] = True
                cond.notify_all()
            bg_thread.join()
        wall_s = time.monotonic() - t0
    if bg_box["error"] is not None:
        raise bg_box["error"]
    bg_streams = bg_box["results"] or []
    m_after = lib.fetch_metrics(port)
    overlap_s = _compute_overlap_s([fg], bg_streams)
    fg_admitted = _eval_foreground_admitted(bg_box.get("slots_mid"))
    return {
        "scenario": "desktop_coexist",
        "engine": engine,
        "warmup_policy": "fresh_slot_pool",
        "fresh_slot_pool": fresh_pool,
        "foreground_admitted_verified": fg_admitted,
        "calibrated_fg_prompt_tokens": fg_toks,
        "calibrated_bg_prompt_tokens": bg_toks,
        "tokenized_calibration": cal,
        "bg_triggered_by_decode": bool(bg_box["triggered_by_decode"]),
        "overlap_s": overlap_s,
        "overlap_verified": overlap_s > 0.0,
        "foreground": _aggregate_streams([fg], fg["wall_s"]),
        "background": _aggregate_streams(bg_streams, wall_s),
        "summary": _aggregate_streams([fg] + bg_streams, wall_s),
        "server_metrics_delta": lib.metrics_delta(m_before, m_after, engine=engine),
        "sampled_process_rss_bytes": rss.summary(),
    }


def run_batch_etl(port, opts, pid=None, engine="rustymetal"):
    """8 async workers sharing a rubric prefix + unique documents."""
    n = min(opts["etl_workers"], max(2, opts["slots"]))
    rubric_text, rubric_toks, cal = lib.calibrate_text(port, max(128, opts["prefix_tokens"] // 4))
    doc_text, doc_toks, _ = lib.calibrate_text(port, opts["bg_prompt_tokens"])
    decode_tokens = opts["decode_tokens"]
    warmup_policy = "rubric_prime_1tok" if not opts["no_warmup"] else "disabled"
    if not opts["no_warmup"]:
        lib.stream_completion(port, _base_req(rubric_text, 1, 0.0, seed=1, cache_prompt=True), timeout=opts["timeout"])

    m_before = lib.fetch_metrics(port)
    with lib.RssSampler(pid) as rss:
        t0 = time.monotonic()
        specs = [
            (_base_req(f"{rubric_text}\n--- record {i} ---\n{doc_text}", decode_tokens, 0.0, seed=500 + i), None)
            for i in range(n)
        ]
        streams = _run_concurrent(port, specs, opts["timeout"])
        wall_s = time.monotonic() - t0
    m_after = lib.fetch_metrics(port)
    overlap_s = _compute_concurrent_overlap_s(streams)
    agg = _aggregate_streams(streams, wall_s)
    return {
        "scenario": "batch_etl",
        "engine": engine,
        "n_workers": n,
        "warmup_policy": warmup_policy,
        "calibrated_common_prefix_tokens": rubric_toks,
        "calibrated_doc_tokens": doc_toks,
        "tokenized_calibration": cal,
        "overlap_s": overlap_s,
        "overlap_verified": overlap_s > 0.0,
        "summary": agg,
        "server_metrics_delta": lib.metrics_delta(m_before, m_after, engine=engine),
        "sampled_process_rss_bytes": rss.summary(),
    }


SCENARIO_RUNNERS = {
    "coding_swarm": run_coding_swarm,
    "best_of_n": run_best_of_n,
    "desktop_coexist": run_desktop_coexist,
    "batch_etl": run_batch_etl,
}


def check_scenario_validity(run_doc, require_radix_trunk_mma=False, engine=None):
    """Evaluate validity gates for one scenario run; return `(ok, reasons)`."""
    reasons = []
    scen = run_doc.get("scenario")
    eff_engine = engine if engine is not None else run_doc.get("engine", "rustymetal")
    if not run_doc.get("overlap_verified"):
        reasons.append("no verified temporal overlap between concurrent waves")
    if scen == "coding_swarm" and not run_doc.get("wave2_triggered_by_decode"):
        reasons.append("wave 2 was not triggered by wave-1 decode progress")
    if scen == "desktop_coexist":
        if not run_doc.get("bg_triggered_by_decode"):
            reasons.append("background wave was not triggered by foreground decode progress")
        fresh = run_doc.get("fresh_slot_pool")
        admitted = run_doc.get("foreground_admitted_verified")
        if eff_engine == "rustymetal":
            if fresh is not True:
                reasons.append(f"desktop_coexist requires positive fresh /slots evidence (got {fresh!r})")
            if admitted is not True:
                reasons.append(f"desktop_coexist requires positive foreground /slots admission evidence (got {admitted!r})")
        else:
            if fresh is False:
                reasons.append("desktop_coexist did not start with a fresh idle slot pool")
            if admitted is False:
                reasons.append("foreground stream was not observed active on /slots")
    if scen == "best_of_n":
        seeds = run_doc.get("seeds") or []
        if len(seeds) < 2 or len(set(seeds)) != len(seeds):
            reasons.append("best_of_n requires >= 2 distinct fixed seeds")
        if not (isinstance(run_doc.get("temperature"), (int, float)) and run_doc["temperature"] > 0.0):
            reasons.append("best_of_n requires nonzero temperature > 0")
    if scen in ("coding_swarm", "best_of_n") and run_doc.get("shared_prefix_reuse_verified") is False:
        reasons.append("shared-prefix prompt_token_reuse_tokens == 0 despite warmup")
    if require_radix_trunk_mma and scen in ("coding_swarm", "best_of_n"):
        delta = (run_doc.get("server_metrics_delta") or {}).get("counters") or {}
        dispatches = delta.get("radix_trunk_mma_dispatches_total")
        if dispatches is None or dispatches <= 0:
            reasons.append(f"radix_trunk_mma_dispatches_total={dispatches!r} (required > 0)")
    return (len(reasons) == 0), reasons


def summarize_scenario(name, runs, require_radix_trunk_mma=False, engine=None):
    """Aggregate repeated runs of one scenario."""
    all_reasons = []
    for idx, r in enumerate(runs):
        ok, rs = check_scenario_validity(r, require_radix_trunk_mma=require_radix_trunk_mma, engine=engine)
        r["validity"] = {"ok": ok, "reasons": rs}
        if not ok:
            all_reasons.extend(f"run[{idx}]: {m}" for m in rs)
    tok_s_vals = [r["summary"]["aggregate_decode_tok_s"] for r in runs]
    med_tok_s = lib.median_or_none(tok_s_vals) if (runs and all(v is not None for v in tok_s_vals)) else None
    out = {
        "scenario": name,
        "repeats": len(runs),
        "validity": {"ok": len(all_reasons) == 0, "reasons": all_reasons},
        "median_aggregate_decode_tok_s": med_tok_s,
        "median_sse_delta_ttft_p95_ms": lib.median_or_none([r["summary"]["sse_delta_ttft"]["p95_ms"] for r in runs]),
        "median_sse_delta_itl_p95_ms": lib.median_or_none([r["summary"]["sse_delta_itl"]["p95_ms"] for r in runs]),
        "runs": runs,
    }
    if name == "desktop_coexist":
        out["median_fg_sse_delta_itl_p95_ms"] = lib.median_or_none(
            [r["foreground"]["sse_delta_itl"]["p95_ms"] for r in runs]
        )
        out["median_fg_stalls_gt30ms"] = lib.median_or_none(
            [r["foreground"]["stalls"]["sse_delta_itl_gt30ms_count"] for r in runs]
        )
        out["median_fg_stalls_gt50ms"] = lib.median_or_none(
            [r["foreground"]["stalls"]["sse_delta_itl_gt50ms_count"] for r in runs]
        )
    return out


def compute_comparison(rmx_scenarios, llama_scenarios):
    """Emit parity ratios only when both sides are valid and have comparable positive metrics."""
    by_name = {s["scenario"]: s for s in llama_scenarios}
    ratios = []
    for rs in rmx_scenarios:
        ls = by_name.get(rs["scenario"])
        if ls is None:
            continue
        rmx_ok = bool((rs.get("validity") or {}).get("ok"))
        llama_ok = bool((ls.get("validity") or {}).get("ok"))
        comparable = rmx_ok and llama_ok
        ratio_for = lambda k: lib.parity_ratio(rs.get(k), ls.get(k)) if comparable else None
        entry = {
            "scenario": rs["scenario"],
            "comparable": comparable,
            "rustymetal_valid": rmx_ok,
            "llama_server_valid": llama_ok,
            "aggregate_decode_tok_s_ratio": ratio_for("median_aggregate_decode_tok_s"),
            "sse_delta_ttft_p95_ms_ratio": ratio_for("median_sse_delta_ttft_p95_ms"),
            "sse_delta_itl_p95_ms_ratio": ratio_for("median_sse_delta_itl_p95_ms"),
        }
        if rs["scenario"] == "desktop_coexist":
            entry["fg_sse_delta_itl_p95_ms_ratio"] = ratio_for("median_fg_sse_delta_itl_p95_ms")
        ratios.append(entry)
    return {"parity_ratios": ratios}


def collect_invalid_scenarios(rmx_scenarios, llama_doc=None):
    """Collect invalid scenario labels across candidate (`rustymetal`) and baseline (`llama-server`)."""
    failed = [f"rustymetal:{s['scenario']}" for s in rmx_scenarios if not (s.get("validity") or {}).get("ok")]
    if llama_doc is not None:
        failed.extend(
            f"llama-server:{s['scenario']}"
            for s in llama_doc.get("scenarios", [])
            if not (s.get("validity") or {}).get("ok")
        )
    return failed


def run_engine_suite(engine, cmd_fn, opts, tmpdir, require_radix_trunk_mma=False):
    """Run all selected scenarios against one server engine with fresh server on desktop_coexist."""
    results = []
    props_seen = None
    for name in opts["scenarios"]:
        runner = SCENARIO_RUNNERS[name]
        runs = []
        for _ in range(opts["repeats"]):
            port = lib.free_port()
            cmd = cmd_fn(port)
            with lib.ServerProcess(cmd, port, tmpdir, engine=engine) as srv:
                if props_seen is None:
                    props_seen = lib.fetch_json_opt(port, "/props")
                pid = srv.proc.pid if srv.proc is not None else None
                runs.append(runner(port, opts, pid=pid, engine=engine))
        results.append(summarize_scenario(name, runs, require_radix_trunk_mma=require_radix_trunk_mma, engine=engine))
    return results, props_seen


# --- CLI --------------------------------------------------------------------------------------

VALUE_OPTS = {
    "--model": "model", "-m": "model", "--out": "out",
    "--profile": "profile", "--scenarios": "scenarios",
    "--slots": "slots", "--ctx-size": "ctx_size", "--prefill-chunk": "prefill_chunk",
    "--coop-prefill-chunk": "coop_chunk", "--repeats": "repeats",
    "--prefix-tokens": "prefix_tokens", "--bg-prompt-tokens": "bg_prompt_tokens",
    "--decode-tokens": "decode_tokens", "--fg-decode-tokens": "fg_decode_tokens",
    "--best-of-n": "best_of_n", "--best-of-n-temp": "best_of_n_temp",
    "--etl-workers": "etl_workers", "--wave-trigger-deltas": "wave_trigger_deltas",
    "--server-bin": "server_bin", "--server-sha": "server_sha",
    "--llama-server-bin": "llama_server_bin", "--timeout": "timeout",
}


def parse_args(argv):
    opts = {
        "model": "qwen3-8b", "out": "bench-serve-profiles.json",
        "profile": "auto", "scenarios": ",".join(lib.SCENARIOS),
        "slots": "8", "ctx_size": "8192", "prefill_chunk": None, "coop_chunk": None,
        "repeats": "1", "prefix_tokens": "1024", "bg_prompt_tokens": "1024",
        "decode_tokens": "64", "fg_decode_tokens": "128",
        "best_of_n": "8", "best_of_n_temp": "0.7", "etl_workers": "8",
        "wave_trigger_deltas": "4", "server_bin": None, "server_sha": None,
        "compare_llama_server": False, "llama_server_bin": "llama-server",
        "require_radix_trunk_mma": False, "allow_dirty": False,
        "skip_idle_check": False, "no_warmup": False, "timeout": "600",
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
        elif a == "--compare-llama-server":
            opts["compare_llama_server"] = True
        elif a == "--require-radix-trunk-mma":
            opts["require_radix_trunk_mma"] = True
        elif a == "--no-warmup":
            opts["no_warmup"] = True
        elif a in VALUE_OPTS:
            if i + 1 >= len(argv):
                lib.refuse(f"{a} needs a value")
            opts[VALUE_OPTS[a]] = argv[i + 1]
            i += 1
        else:
            lib.refuse(f"unknown option: {a}")
        i += 1

    if opts["profile"] not in lib.PROFILES:
        lib.refuse(f"unknown --profile {opts['profile']!r} (expected auto, interactive, code, desktop, team, or batch)")
    raw_scens = [s.strip() for s in opts["scenarios"].split(",") if s.strip()]
    if not raw_scens:
        lib.refuse("--scenarios must not be empty")
    for name in raw_scens:
        if name not in lib.SCENARIOS:
            lib.refuse(f"unknown scenario {name!r} (expected coding_swarm, best_of_n, desktop_coexist, batch_etl)")
    opts["scenarios"] = raw_scens

    try:
        for k in ("slots", "ctx_size", "repeats", "prefix_tokens", "bg_prompt_tokens",
                  "decode_tokens", "fg_decode_tokens", "best_of_n", "etl_workers", "wave_trigger_deltas"):
            opts[k] = int(opts[k])
        for k in ("prefill_chunk", "coop_chunk"):
            if opts[k] is not None:
                opts[k] = int(opts[k])
        for k in ("best_of_n_temp", "timeout"):
            opts[k] = float(opts[k])
    except ValueError as exc:
        lib.refuse(f"invalid numeric option value: {exc}")

    if opts["slots"] < 2 or opts["ctx_size"] < 64 or opts["repeats"] < 1:
        lib.refuse("--slots must be >= 2, --ctx-size >= 64, --repeats >= 1")
    if not (math.isfinite(opts["best_of_n_temp"]) and opts["best_of_n_temp"] > 0.0):
        lib.refuse("--best-of-n-temp must be a finite positive float (> 0)")
    if not (math.isfinite(opts["timeout"]) and opts["timeout"] > 0.0):
        lib.refuse("--timeout must be a finite positive float")
    return opts


def main(argv=None):
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    opts = parse_args(sys.argv[1:] if argv is None else argv)
    harness_sha = lib.git_head(lib.ROOT)
    dirty = lib.require_clean_tree(lib.ROOT, allow_dirty=opts["allow_dirty"])
    idle = lib.require_idle(skip=opts["skip_idle_check"])
    llama_bin = lib.verify_llama_server(opts["llama_server_bin"]) if opts["compare_llama_server"] else None
    model_path = lib.resolve_model_path(opts["model"])
    if not os.path.exists(model_path):
        lib.refuse(f"model not found: {model_path}")
    server_bin = lib.ensure_server_binary(
        lib.ROOT, harness_sha, server_bin=opts["server_bin"], server_sha=opts["server_sha"], dirty=dirty
    )
    machine = lib.machine_info()

    tmpdir = tempfile.mkdtemp(prefix="serve-profiles-")
    try:
        rmx_cmd = lambda port: lib.rustymetal_serve_cmd(
            server_bin["path"], model_path, port, opts["profile"],
            opts["slots"], opts["ctx_size"], opts["prefill_chunk"], opts["coop_chunk"],
        )
        rmx_scens, rmx_props = run_engine_suite(
            "rustymetal", rmx_cmd, opts, tmpdir, require_radix_trunk_mma=opts["require_radix_trunk_mma"]
        )
        llama_doc = None
        comparison = None
        if llama_bin is not None:
            ls_cmd = lambda port: lib.llama_server_cmd(llama_bin, model_path, port, opts["slots"], opts["ctx_size"])
            ls_scens, ls_props = run_engine_suite("llama-server", ls_cmd, opts, tmpdir, require_radix_trunk_mma=False)
            llama_doc = {"binary": llama_bin, "props": ls_props, "scenarios": ls_scens}
            comparison = compute_comparison(rmx_scens, ls_scens)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

    doc = {
        "schema": lib.SCHEMA,
        "harness_sha": harness_sha,
        "branch": lib.git_branch(lib.ROOT),
        "dirty": list(dirty),
        "date": time.strftime("%F %T"),
        "machine": machine,
        "idle": idle,
        "server": {
            "engine": "rustymetal",
            "path": server_bin["path"],
            "commit": server_bin["commit"],
            "expected_sha": server_bin["expected_sha"],
            "built": bool(server_bin["built"]),
            "profile": opts["profile"],
            "effective_slots": (rmx_props or {}).get("total_slots", opts["slots"]),
            "effective_ctx_size": ((rmx_props or {}).get("default_generation_settings") or {}).get("n_ctx", opts["ctx_size"]),
            "props": rmx_props,
        },
        "config": {
            "model": model_path,
            "scenarios": opts["scenarios"],
            "repeats": opts["repeats"],
            "profile": opts["profile"],
            "slots": opts["slots"],
            "ctx_size": opts["ctx_size"],
            "prefix_tokens": opts["prefix_tokens"],
            "bg_prompt_tokens": opts["bg_prompt_tokens"],
            "decode_tokens": opts["decode_tokens"],
            "fg_decode_tokens": opts["fg_decode_tokens"],
            "require_radix_trunk_mma": opts["require_radix_trunk_mma"],
            "warmup_policy": "disabled" if opts["no_warmup"] else "enabled",
        },
        "scenarios": rmx_scens,
    }
    if llama_doc is not None:
        doc["llama_server"] = llama_doc
        doc["comparison"] = comparison

    with open(opts["out"], "w") as f:
        json.dump(doc, f, indent=1)
    print(f"wrote {opts['out']}", flush=True)
    failed = collect_invalid_scenarios(rmx_scens, llama_doc)
    if failed:
        sys.exit(f"scenario validity check failed: {', '.join(failed)}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
    except OSError as exc:
        if exc.errno is not None and exc.errno != errno.EINTR:
            raise
        sys.exit(130)
