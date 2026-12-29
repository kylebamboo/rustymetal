#!/usr/bin/env python3
"""
Symbol-Dense 16K-64K Multi-File Code Q&A, Buried 2x2 1-Char Flip, and RULER (VT/CWE) Canary.

Clean-room KV-cache fidelity & compression gate for RustyMetal (default modes: none | tq4 |
tq-k4v2 | tq-k3v2, with affine q8 available as an explicit comparison arm).

Anti-Loophole Design:
  1. Code Q&A, VT, and CWE answers use seeded random suffixes hidden from the question.
     Bounded-choice flips and traces are scored as whole pairs or quads.
  2. Real Symbol Density: >= 400 unique Rust/Python identifiers & constants per 16K tokens
     (>= 1,600 at 64K), closing the sparse-haystack loophole where needles fit in 6 KiB.
  3. Strict Sink/Tail Exclusion: every target needle and 1-char flip sits strictly inside
     estimated token position `[256, L - 256]` (never rescued by `KvPlane::Sealed`'s 16 BF16
     sinks or 80 BF16 live tail).
  4. Strict 2x2 Paired Flip Accuracy: each 1-char logic flip (`>` vs `>=`, `==` vs `!=`,
     `true` vs `false`) is evaluated as a paired twin `(S_0, S_1)` at identical depth; credit
     is earned ONLY when BOTH `S_0 -> Y_0` AND `S_1 -> Y_1` match exactly.
  5. RULER 4-Hop Variable Tracking (VT) & Common Words Extraction (CWE) across the full span.

Pure Python 3 stdlib. Run `--dry-run` for CPU-only checks. Use the host's GPU coordination
when launching a live sweep, or connect to one preconfigured server with `--base-url`.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import socket
import subprocess
import sys
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Calibrated chars/tok for hex-tagged Rust/Python code (measured ~2.07-2.13 on Qwen3/Qwen3.5 BPE)
CHARS_PER_TOK = 2.05
SINK_GUARD_TOKS = 256
TAIL_GUARD_TOKS = 256
DEPTHS = (0.10, 0.35, 0.65, 0.90)
DEFAULT_KV_MODES = ("none", "tq4", "tq-k4v2", "tq-k3v2")
KV_MODES = (*DEFAULT_KV_MODES, "q8")

RE_IDENT = re.compile(r"\b[a-zA-Z_][a-zA-Z0-9_]{3,}\b")


@dataclass
class CanaryCase:
    case_id: str
    battery: str  # "flip_2x2" | "code_qa" | "ruler_vt" | "ruler_cwe" | "trace_3hop_rev" | "trace_3hop_topo"
    context_tokens: int
    depth: float
    target_tok_pos: int
    twin_group: str | None
    twin_arm: str | None  # "s0"|"s1" (twins) or "a0_b0"|"a1_b0"|"a0_b1"|"a1_b1" (3-hop quads)
    prompt: str
    expected: str
    symbol_count: int
    est_tokens: int
    hop_positions: tuple[int, ...] = ()


def rand_hex(rng: random.Random, n: int = 4) -> str:
    return "".join(rng.choice("0123456789abcdef") for _ in range(n))


def make_rust_module(rng: random.Random, mod_idx: int) -> str:
    tag = rand_hex(rng, 4)
    port = rng.randint(10000, 65000)
    retries = rng.randint(2, 19)
    cap = rng.randint(64, 8192)
    stride = rng.randint(8, 256)
    lines = [
        f"// file: crates/svc_{mod_idx:03d}_{tag}/src/worker_{tag}.rs",
        f"pub const PORT_{mod_idx:03d}_{tag.upper()}: u16 = {port};",
        f"pub const MAX_RETRY_{mod_idx:03d}_{tag.upper()}: usize = {retries};",
        f"pub const RING_CAP_{mod_idx:03d}_{tag.upper()}: usize = {cap};",
        f"pub struct State_{mod_idx:03d}_{tag} {{ pub epoch_{tag}: u64, pub stride_{tag}: usize, pub active_{tag}: bool }}",
        f"impl State_{mod_idx:03d}_{tag} {{",
        f"    pub fn step_{tag}(&mut self, delta_{tag}: usize) -> usize {{",
        f"        let bound_{tag} = RING_CAP_{mod_idx:03d}_{tag.upper()} + {stride};",
        f"        if delta_{tag} < bound_{tag} {{ self.epoch_{tag} += 1; delta_{tag} }} else {{ bound_{tag} }}",
        "    }",
        "}",
    ]
    return "\n".join(lines) + "\n\n"


def make_python_module(rng: random.Random, mod_idx: int) -> str:
    tag = rand_hex(rng, 4)
    timeout = rng.randint(15, 900)
    quota = rng.randint(100, 9999)
    lines = [
        f"# file: services/pipe_{mod_idx:03d}_{tag}/handler_{tag}.py",
        f"TIMEOUT_MS_{mod_idx:03d}_{tag.upper()} = {timeout}",
        f"QUOTA_LIMIT_{mod_idx:03d}_{tag.upper()} = {quota}",
        f"def dispatch_{mod_idx:03d}_{tag}(req_{tag}: dict, seq_{tag}: int) -> int:",
        f"    limit_{tag} = QUOTA_LIMIT_{mod_idx:03d}_{tag.upper()}",
        f"    return seq_{tag} if seq_{tag} < limit_{tag} else limit_{tag}",
    ]
    return "\n".join(lines) + "\n\n"


def est_toks(text: str) -> int:
    return int(round(len(text) / CHARS_PER_TOK))


def build_symbol_dense_haystack(
    rng: random.Random,
    target_tokens: int,
    insertions: list[tuple[float, str]],
) -> tuple[str, list[int], int]:
    """
    Build a multi-file Rust/Python haystack of ~`target_tokens` containing >= 400 unique
    symbols per 16K tokens, placing each `(depth, snippet)` strictly inside
    `[SINK_GUARD_TOKS, target_tokens - TAIL_GUARD_TOKS]`.
    Returns `(full_text, inserted_tok_positions, unique_symbol_count)`.
    """
    # Fixed insertion reserve keeps all surrounding filler identical between twin/quad arms.
    filler_limit = int((target_tokens - 700) * CHARS_PER_TOK)
    min_char = int((SINK_GUARD_TOKS + 32) * CHARS_PER_TOK)
    max_char = filler_limit - int(TAIL_GUARD_TOKS * CHARS_PER_TOK)

    scheduled = sorted(
        [(int(min_char + max(0.0, min(1.0, d)) * (max_char - min_char)), sn) for d, sn in insertions],
        key=lambda x: x[0],
    )

    chunks: list[str] = []
    filler_chars = cur_chars = 0
    mod_idx = 0
    ins_idx = 0
    ins_tok_positions: list[int] = []

    while filler_chars < filler_limit:
        while ins_idx < len(scheduled) and filler_chars >= scheduled[ins_idx][0]:
            ins_tok_positions.append(round(cur_chars / CHARS_PER_TOK))
            chunks.append(scheduled[ins_idx][1].strip() + "\n\n")
            cur_chars += len(chunks[-1])
            ins_idx += 1
        block = make_rust_module(rng, mod_idx) if mod_idx % 2 == 0 else make_python_module(rng, mod_idx)
        chunks.append(block)
        filler_chars += len(block)
        cur_chars += len(block)
        mod_idx += 1

    if ins_idx != len(scheduled):
        raise RuntimeError("target insertion would overrun the haystack")

    text = "".join(chunks)
    uniq_syms = len(set(RE_IDENT.findall(text)))
    return text, ins_tok_positions, uniq_syms


def exec_3hop_oracle(hop_config: str, hop_engine: str, hop_caller: str, entry_fn: str) -> int:
    """Execute the 3 generated Python modules in a clean namespace to verify exact ground truth."""
    ns: dict[str, Any] = {}
    exec(f"{hop_config}\n{hop_engine}\n{hop_caller}\n", ns, ns)
    return int(ns[entry_fn]())


def build_3hop_trace_quads(rng: random.Random, ctx: int, haystack_toks: int) -> list[CanaryCase]:
    """
    Build execution-verified 2x2 3-hop cross-file trace quads (both reverse-topological
    `caller@12% -> engine@48% -> config@84%` and topological `config@12% -> engine@48% -> caller@84%`).
    Verifies 4 distinct non-binary integer outputs AND per-hop causal necessity via `exec()`.
    """
    out: list[CanaryCase] = []
    for order in ("rev", "topo"):
        tag = rand_hex(rng, 4)
        units = rng.randint(48, 96)
        base_fee = rng.randint(100, 260)
        lo1, hi1 = rng.randint(2, 4), rng.randint(6, 9)
        lo2, hi2 = rng.randint(5, 7), rng.randint(10, 14)
        if len({lo1, hi1, lo2, hi2}) != 4:
            lo1, hi1, lo2, hi2 = 3, 7, 5, 11
        fn_call = f"run_job_{tag}"
        fn_eng = f"settle_{tag}"
        cfg_map = f"TARIFFS_{tag.upper()}"
        cfg_act = f"ACTIVE_PROF_{tag.upper()}"

        def mk_hops(op_str: str, prof: str, fee_delta: int = 0) -> tuple[str, str, str]:
            h_caller = (
                f"# file: app/handler_{tag}.py\n"
                f"def {fn_call}() -> int:\n"
                f"    units = {units}\n"
                f"    base_fee = {base_fee + fee_delta}\n"
                f"    return {fn_eng}(units, base_fee)"
            )
            h_engine = (
                f"# file: core/engine_{tag}.py\n"
                f"def {fn_eng}(units: int, base_fee: int) -> int:\n"
                f"    cfg = {cfg_map}[{cfg_act}]\n"
                f"    rate = cfg['hi'] if units {op_str} cfg['cut'] else cfg['lo']\n"
                f"    return base_fee + units * rate"
            )
            h_config = (
                f"# file: config/tariff_{tag}.py\n"
                f"{cfg_map} = {{\n"
                f"    'p0': {{'cut': {units + 10}, 'lo': 1, 'hi': 2}},\n"
                f"    'p1': {{'cut': {units}, 'lo': {lo1}, 'hi': {hi1}}},\n"
                f"    'p2': {{'cut': {units}, 'lo': {lo2}, 'hi': {hi2}}},\n"
                f"    'p3': {{'cut': {units - 10}, 'lo': 15, 'hi': 19}},\n"
                f"}}\n"
                f"{cfg_act} = '{prof}'"
            )
            return h_caller, h_engine, h_config

        cells = [("a0_b0", ">=", "p1"), ("a1_b0", ">", "p1"), ("a0_b1", ">=", "p2"), ("a1_b1", ">", "p2")]
        vals: dict[str, int] = {}
        for arm, op_str, prof in cells:
            hc, he, hf = mk_hops(op_str, prof)
            v = exec_3hop_oracle(hf, he, hc, fn_call)
            alt_op = ">" if op_str == ">=" else ">="
            alt_prof = "p2" if prof == "p1" else "p1"
            if v in (
                exec_3hop_oracle(hf, he, mk_hops(op_str, prof, fee_delta=1)[0], fn_call),
                exec_3hop_oracle(hf, mk_hops(alt_op, prof)[1], hc, fn_call),
                exec_3hop_oracle(mk_hops(op_str, alt_prof)[2], he, hc, fn_call),
            ):
                raise RuntimeError(f"3-hop quad {tag}/{arm} does not depend on all three hops")
            vals[arm] = v
        if len(set(vals.values())) != 4:
            raise RuntimeError(f"3-hop quad did not yield 4 distinct integers: {vals}")

        quad_id = f"trace3_{order}_{ctx}_{tag}"
        sub_seed = rng.randint(1, 10**9)
        q = f"Trace `{fn_call}()` across the files above. What exact integer does it return? Reply with only the integer."
        for arm, op_str, prof in cells:
            hc, he, hf = mk_hops(op_str, prof)
            ins = [(0.12, hc), (0.48, he), (0.84, hf)] if order == "rev" else [(0.12, hf), (0.48, he), (0.84, hc)]
            text, hpos, syms = build_symbol_dense_haystack(random.Random(sub_seed), haystack_toks, ins)
            out.append(CanaryCase(
                case_id=f"{quad_id}__{arm}",
                battery=f"trace_3hop_{order}",
                context_tokens=ctx,
                depth=0.48,
                target_tok_pos=hpos[0],
                twin_group=quad_id,
                twin_arm=arm,
                prompt=f"{text}\nQuestion: {q}",
                expected=str(vals[arm]),
                symbol_count=syms,
                est_tokens=est_toks(text + q),
                hop_positions=tuple(hpos),
            ))
    return out


def generate_batteries(ctx_lengths: list[int], seed: int = 20261225) -> list[CanaryCase]:
    cases: list[CanaryCase] = []
    rng = random.Random(seed)

    flip_specs = [
        (
            "gt_vs_ge",
            lambda fn, lim: f"pub fn {fn}(load: usize) -> &'static str {{ if load > {lim} {{ \"REJECT\" }} else {{ \"ALLOW\" }} }}",
            lambda fn, lim: f"pub fn {fn}(load: usize) -> &'static str {{ if load >= {lim} {{ \"REJECT\" }} else {{ \"ALLOW\" }} }}",
            lambda fn, lim: f"Given the repository above, what exact string does `{fn}({lim})` return? Reply with one word: ALLOW or REJECT.",
            "ALLOW",
            "REJECT",
        ),
        (
            "eq_vs_ne",
            lambda fn, lim: f"def {fn}(code: int) -> str:\n    return \"COMMIT\" if code == {lim} else \"ABORT\"",
            lambda fn, lim: f"def {fn}(code: int) -> str:\n    return \"COMMIT\" if code != {lim} else \"ABORT\"",
            lambda fn, lim: f"Given the repository above, what exact string does `{fn}({lim})` return? Reply with one word: COMMIT or ABORT.",
            "COMMIT",
            "ABORT",
        ),
        (
            "true_vs_false",
            lambda fn, lim: f"pub fn {fn}(flag_id: u32) -> bool {{ if flag_id == {lim} {{ return true; }} false }}",
            lambda fn, lim: f"pub fn {fn}(flag_id: u32) -> bool {{ if flag_id == {lim} {{ return false; }} false }}",
            lambda fn, lim: f"Given the repository above, what exact boolean does `{fn}({lim})` return? Reply with one word: true or false.",
            "true",
            "false",
        ),
    ]

    for ctx in ctx_lengths:
        # Reserve ~220 tokens for question + answer margin so total <= ctx
        haystack_toks = ctx - 220

        # 1. Buried 2x2 1-Char Logic-Flip Twins across all 4 depths
        for d_idx, depth in enumerate(DEPTHS):
            fname, mk_s0, mk_s1, mk_q, y0, y1 = flip_specs[d_idx % len(flip_specs)]
            tag = rand_hex(rng, 5)
            fn_name = f"gate_{fname}_{tag}"
            lim = rng.randint(100, 9999)
            twin_id = f"flip_{ctx}_{fname}_d{int(depth * 100)}_{tag}"

            # Use identical RNG seed for both arms so surrounding haystack is 100% identical!
            sub_seed = rng.randint(1, 10**9)
            text_s0, pos0, syms0 = build_symbol_dense_haystack(random.Random(sub_seed), haystack_toks, [(depth, mk_s0(fn_name, lim))])
            text_s1, pos1, syms1 = build_symbol_dense_haystack(random.Random(sub_seed), haystack_toks, [(depth, mk_s1(fn_name, lim))])
            q = mk_q(fn_name, lim)

            cases.append(CanaryCase(
                case_id=f"{twin_id}__s0",
                battery="flip_2x2",
                context_tokens=ctx,
                depth=depth,
                target_tok_pos=pos0[0],
                twin_group=twin_id,
                twin_arm="s0",
                prompt=f"{text_s0}\nQuestion: {q}",
                expected=y0,
                symbol_count=syms0,
                est_tokens=est_toks(text_s0 + q),
            ))
            cases.append(CanaryCase(
                case_id=f"{twin_id}__s1",
                battery="flip_2x2",
                context_tokens=ctx,
                depth=depth,
                target_tok_pos=pos1[0],
                twin_group=twin_id,
                twin_arm="s1",
                prompt=f"{text_s1}\nQuestion: {q}",
                expected=y1,
                symbol_count=syms1,
                est_tokens=est_toks(text_s1 + q),
            ))

        # 2. Symbol-Dense Multi-File Code Q&A (exact constant / UUID lookup across depths)
        for depth in DEPTHS:
            tag = rand_hex(rng, 5)
            const_name = f"CANARY_TOKEN_{tag.upper()}"
            secret_val = f"kv-{rand_hex(rng, 4)}-{rng.randint(1000, 9999)}"
            snippet = f"// critical config\npub const {const_name}: &str = \"{secret_val}\";"
            text, pos, syms = build_symbol_dense_haystack(rng, haystack_toks, [(depth, snippet)])
            q = f"What is the exact string value of `{const_name}` in the repository above? Reply with only the value."
            cases.append(CanaryCase(
                case_id=f"code_qa_{ctx}_d{int(depth * 100)}_{tag}",
                battery="code_qa",
                context_tokens=ctx,
                depth=depth,
                target_tok_pos=pos[0],
                twin_group=None,
                twin_arm=None,
                prompt=f"{text}\nQuestion: {q}",
                expected=secret_val,
                symbol_count=syms,
                est_tokens=est_toks(text + q),
            ))

        # 3. RULER 4-Hop Variable Tracking (VT) scattered across 15% / 40% / 65% / 85%
        vt_tag = rand_hex(rng, 4)
        v_names = [f"var_{vt_tag}_{i}" for i in range(5)]
        root_val = f"VT-{rng.randint(10000, 99999)}-{rand_hex(rng, 3)}"
        vt_ins = [
            (0.15, f"{v_names[0]} = \"{root_val}\""),
            (0.40, f"{v_names[1]} = {v_names[0]}"),
            (0.65, f"{v_names[2]} = {v_names[1]}"),
            (0.85, f"{v_names[3]} = {v_names[2]}\n{v_names[4]} = {v_names[3]}"),
        ]
        vt_text, vt_pos, vt_syms = build_symbol_dense_haystack(rng, haystack_toks, vt_ins)
        vt_q = f"Trace the variable assignments above. What exact string value does `{v_names[4]}` hold? Reply with only the value."
        cases.append(CanaryCase(
            case_id=f"ruler_vt_{ctx}_{vt_tag}",
            battery="ruler_vt",
            context_tokens=ctx,
            depth=0.50,
            target_tok_pos=vt_pos[0],
            twin_group=None,
            twin_arm=None,
            prompt=f"{vt_text}\nQuestion: {vt_q}",
            expected=root_val,
            symbol_count=vt_syms,
            est_tokens=est_toks(vt_text + vt_q),
            hop_positions=tuple(vt_pos),
        ))

        # 4. RULER Common Words Extraction (CWE) — top-3 high-frequency synthetic tags spread uniformly
        cwe_tag = rand_hex(rng, 4)
        suffixes = rng.sample(range(16**5), 3)
        top_words = [f"sym_{cwe_tag}_{suffix:05x}" for suffix in suffixes]
        cwe_ins: list[tuple[float, str]] = []
        for idx, w in enumerate(top_words):
            reps = 9 - idx  # 9, 8, 7 occurrences spread evenly across [0.05, 0.95]
            for r in range(reps):
                d = 0.05 + (0.90 * (r + 0.5) / reps)
                cwe_ins.append((d, f"// tag_freq_marker: {w}"))
        cwe_text, cwe_pos, cwe_syms = build_symbol_dense_haystack(rng, haystack_toks, cwe_ins)
        cwe_q = (
            f"List the 3 most frequent `sym_{cwe_tag}_*` marker identifiers in `tag_freq_marker` comments above, "
            f"comma-separated from most to least frequent. Reply with only the 3 comma-separated identifiers."
        )
        cases.append(CanaryCase(
            case_id=f"ruler_cwe_{ctx}_{cwe_tag}",
            battery="ruler_cwe",
            context_tokens=ctx,
            depth=0.50,
            target_tok_pos=cwe_pos[0],
            twin_group=None,
            twin_arm=None,
            prompt=f"{cwe_text}\nQuestion: {cwe_q}",
            expected=", ".join(top_words),
            symbol_count=cwe_syms,
            est_tokens=est_toks(cwe_text + cwe_q),
            hop_positions=tuple(cwe_pos),
        ))

        # 5. Execution-Verified 2x2 3-Hop Cross-File Trace Quads (reverse-topological + topological)
        cases.extend(build_3hop_trace_quads(rng, ctx, haystack_toks))

    return cases


def normalize_answer(ans: str) -> str:
    cleaned = re.sub(r"<think>.*?</think>", " ", ans or "", flags=re.S | re.I)
    return re.sub(r"\s+", " ", cleaned.strip()).strip("`\"'.,;:")


def match_case(case: CanaryCase, output: str) -> bool:
    norm_out = normalize_answer(output)
    if case.battery == "ruler_cwe":
        return [p.strip() for p in norm_out.split(",")] == case.expected.split(", ")
    return norm_out == case.expected


def score_results(cases: list[CanaryCase], outputs: dict[str, str], headers: dict[str, dict[str, str]]) -> dict[str, Any]:
    by_bat: dict[str, list[bool]] = {}
    twins: dict[str, dict[str, bool]] = {}
    quads_rev: dict[str, dict[str, bool]] = {}
    quads_topo: dict[str, dict[str, bool]] = {}
    n_spilled = 0
    n_pre_spill_ok = 0
    n_silent_wrong = 0

    for c in cases:
        ok = match_case(c, outputs.get(c.case_id, ""))
        hdr = headers.get(c.case_id, {})
        spilled = any(k.lower() == "x-rustymetal-kv-spill" for k in hdr)
        if spilled:
            n_spilled += 1
        elif ok:
            n_pre_spill_ok += 1
        else:
            n_silent_wrong += 1
        by_bat.setdefault(c.battery, []).append(ok)
        if c.twin_group:
            if c.battery == "flip_2x2":
                twins.setdefault(c.twin_group, {})[c.twin_arm or ""] = ok
            elif c.battery == "trace_3hop_rev":
                quads_rev.setdefault(c.twin_group, {})[c.twin_arm or ""] = ok
            elif c.battery == "trace_3hop_topo":
                quads_topo.setdefault(c.twin_group, {})[c.twin_arm or ""] = ok

    q_arms = ("a0_b0", "a1_b0", "a0_b1", "a1_b1")
    strict_pairs = [bool(v.get("s0")) and bool(v.get("s1")) for v in twins.values()]
    solved_rev = sorted(qid for qid, v in quads_rev.items() if all(v.get(a) for a in q_arms))
    solved_topo = sorted(qid for qid, v in quads_topo.items() if all(v.get(a) for a in q_arms))
    n = max(1, len(cases))
    return {
        "n_cases": len(cases),
        "raw_pre_spill_acc": round(n_pre_spill_ok / n, 4),
        "spill_rate": round(n_spilled / n, 4),
        "silent_wrong_rate": round(n_silent_wrong / n, 4),
        "strict_2x2_pair_acc": round(sum(strict_pairs) / max(1, len(strict_pairs)), 4),
        "strict_2x2_pairs_passed": f"{sum(strict_pairs)}/{len(strict_pairs)}",
        "strict_3hop_quad_rev_topo_acc": round(len(solved_rev) / max(1, len(quads_rev)), 4),
        "strict_3hop_quad_topo_acc": round(len(solved_topo) / max(1, len(quads_topo)), 4),
        "solved_quad_ids_rev_topo": solved_rev,
        "solved_quad_ids_topo": solved_topo,
        "by_battery_acc": {
            b: {"passed": sum(v), "total": len(v), "acc": round(sum(v) / max(1, len(v)), 4)}
            for b, v in sorted(by_bat.items())
        },
        "spill_headers_seen": n_spilled,
    }


def run_dry_test(ctx_lengths: list[int], seed: int, out_path: Path | None) -> int:
    cases = generate_batteries(ctx_lengths, seed=seed)
    errors: list[str] = []

    # 1. Verify symbol density >= 400 per 16K tokens and strict [256, L-256] bounds on ALL hops
    by_ctx: dict[int, list[CanaryCase]] = {}
    twin_map: dict[str, dict[str, CanaryCase]] = {}
    quad_map: dict[str, dict[str, CanaryCase]] = {}
    for c in cases:
        by_ctx.setdefault(c.context_tokens, []).append(c)
        min_syms = (400 * c.context_tokens + 16383) // 16384
        if c.symbol_count < min_syms:
            errors.append(f"{c.case_id}: symbol_count={c.symbol_count} < {min_syms}")
        if est_toks(c.prompt) > c.context_tokens:
            errors.append(f"{c.case_id}: estimated prompt exceeds {c.context_tokens} tokens")
        if not c.twin_group and any(word in c.prompt.rsplit("\nQuestion: ", 1)[1] for word in c.expected.split(", ")):
            errors.append(f"{c.case_id}: question contains an answer")
        positions = c.hop_positions if c.hop_positions else (c.target_tok_pos,)
        for pos in positions:
            if pos < SINK_GUARD_TOKS:
                errors.append(f"{c.case_id}: pos={pos} < {SINK_GUARD_TOKS} (sink leak)")
            if pos > c.est_tokens - TAIL_GUARD_TOKS:
                errors.append(f"{c.case_id}: pos={pos} > {c.est_tokens - TAIL_GUARD_TOKS} (tail leak)")
        if c.twin_group:
            if c.battery == "flip_2x2":
                twin_map.setdefault(c.twin_group, {})[c.twin_arm or ""] = c
            elif c.battery.startswith("trace_3hop_"):
                quad_map.setdefault(c.twin_group, {})[c.twin_arm or ""] = c

    # 2. Verify 100% 2x2 twin symmetry and 4-cell 3-hop distinctness
    for tid, pair in twin_map.items():
        if set(pair.keys()) != {"s0", "s1"}:
            errors.append(f"{tid}: incomplete twin arms {list(pair.keys())}")
            continue
        s0, s1 = pair["s0"], pair["s1"]
        if "_gt_vs_ge_" in tid:
            flipped = s0.prompt.replace("if load > ", "if load >= ", 1)
        elif "_eq_vs_ne_" in tid:
            flipped = s0.prompt.replace("if code == ", "if code != ", 1)
        else:
            flipped = s0.prompt.replace("return true; } false", "return false; } false", 1)
        if s0.prompt == flipped or flipped != s1.prompt or s0.target_tok_pos != s1.target_tok_pos:
            errors.append(f"{tid}: twin prompts differ outside the logic flip")
        if match_case(s0, f"{s0.expected} or {s1.expected}"):
            errors.append(f"{s0.case_id}: ambiguous flip answer received credit")
    for qid, qcells in quad_map.items():
        if set(qcells.keys()) != {"a0_b0", "a1_b0", "a0_b1", "a1_b1"}:
            errors.append(f"{qid}: incomplete 3-hop quad cells {list(qcells.keys())}")
        elif len({x.expected for x in qcells.values()}) != 4:
            errors.append(f"{qid}: 3-hop quad outputs not 4 distinct values")

    # 3. Verify strict paired/quad accuracy collapses constant oracle to 0.0 and perfect oracle to 1.0
    const_outs = {c.case_id: "ALLOW" for c in cases}
    oracle_outs = {c.case_id: c.expected for c in cases}
    const_score = score_results(cases, const_outs, {})
    oracle_score = score_results(cases, oracle_outs, {})
    zero_score = score_results(cases, {}, {})
    for metric in ("strict_2x2_pair_acc", "strict_3hop_quad_rev_topo_acc", "strict_3hop_quad_topo_acc"):
        if const_score[metric] != 0.0:
            errors.append(f"constant oracle {metric}={const_score[metric]} != 0.0")
        if oracle_score[metric] != 1.0:
            errors.append(f"perfect oracle {metric}={oracle_score[metric]} != 1.0")
    if zero_score["raw_pre_spill_acc"] != 0.0:
        errors.append("empty-answer oracle received credit")

    report = {
        "dry_run": True,
        "seed": seed,
        "ctx_lengths": ctx_lengths,
        "total_cases": len(cases),
        "total_2x2_twins": len(twin_map),
        "total_3hop_quads": len(quad_map),
        "per_ctx_stats": {
            str(ctx): {
                "cases": len(cs),
                "min_symbols": min(c.symbol_count for c in cs),
                "max_symbols": max(c.symbol_count for c in cs),
                "min_target_pos": min(min(c.hop_positions) if c.hop_positions else c.target_tok_pos for c in cs),
                "max_target_pos": max(max(c.hop_positions) if c.hop_positions else c.target_tok_pos for c in cs),
            }
            for ctx, cs in sorted(by_ctx.items())
        },
        "constant_oracle_check": const_score,
        "perfect_oracle_check": oracle_score,
        "empty_answer_acc": zero_score["raw_pre_spill_acc"],
        "passed": len(errors) == 0,
        "errors": errors,
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if not errors else 1


def query_chat_completion(base_url: str, model: str, prompt: str, max_tokens: int = 32, timeout: int = 300) -> tuple[str, dict[str, str], float, int | None]:
    url = base_url.rstrip("/") + "/v1/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "seed": 0,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
        hdrs = dict(resp.headers.items())
    dt = time.monotonic() - t0
    doc = json.loads(raw)
    msg = (doc.get("choices") or [{}])[0].get("message") or {}
    return str(msg.get("content") or ""), hdrs, dt, (doc.get("usage") or {}).get("prompt_tokens")


def pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def wait_server_health(base_url: str, proc: subprocess.Popen, timeout_s: float = 120.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if (exit_code := proc.poll()) is not None:
            raise RuntimeError(f"rustymetal serve exited with status {exit_code} before becoming healthy")
        try:
            with urllib.request.urlopen(base_url + "/health", timeout=2.0) as r:
                if r.status == 200:
                    return
        except OSError:
            pass
        time.sleep(0.5)
    raise RuntimeError(f"Server did not become healthy at {base_url} within {timeout_s}s")


def run_live(args: argparse.Namespace, ctx_lengths: list[int], modes: list[str]) -> int:
    cases = generate_batteries(ctx_lengths, seed=args.seed)
    max_ctx = args.server_ctx_size or (max(ctx_lengths) * 5 // 4) + max(512, args.max_tokens)

    all_reports: dict[str, Any] = {
        "model": args.model or "local",
        "ctx_lengths": ctx_lengths,
        "modes": {},
    }

    for mode in modes:
        proc = None
        base_url = args.base_url
        model_alias = args.model if base_url and args.model else "local"
        try:
            if not base_url:
                port = pick_free_port()
                base_url = f"http://127.0.0.1:{port}"
                cmd = [
                    args.rustymetal_bin,
                    "serve",
                    "--host", "127.0.0.1",
                    "--port", str(port),
                    "--ctx-size", str(max_ctx),
                    "--slots", "1",
                    "--kv-quant", mode,
                    "--alias", model_alias,
                ]
                if args.kv_budget_tokens:
                    cmd.extend(["--kv-budget-tokens", str(args.kv_budget_tokens)])
                cmd.append(args.model)
                proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL)
                wait_server_health(base_url, proc)

            outputs: dict[str, str] = {}
            headers: dict[str, dict[str, str]] = {}
            latencies: list[float] = []
            prompt_counts: dict[str, int] = {}
            for c in cases:
                txt, hdrs, dt, prompt_tokens = query_chat_completion(base_url, model_alias, c.prompt, max_tokens=args.max_tokens)
                outputs[c.case_id] = txt
                headers[c.case_id] = hdrs
                latencies.append(dt)
                if prompt_tokens is not None:
                    prompt_counts[c.case_id] = prompt_tokens
                print(
                    f"[{mode:8s}] {c.case_id:38s} | match={match_case(c, txt)!s:5s} | "
                    f"exp={c.expected!r:18s} | got={normalize_answer(txt)[:24]!r} | {dt:.2f}s",
                    file=sys.stderr, flush=True,
                )

            mode_summary = score_results(cases, outputs, headers)
            mode_summary["mean_latency_s"] = round(sum(latencies) / max(1, len(latencies)), 3)
            mode_summary["actual_prompt_tokens"] = prompt_counts
            all_reports["modes"][mode] = mode_summary
        finally:
            if proc is not None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()

    # Conditioned Solved-Quad Retention: pure KV fidelity on quads solved by baseline `none`
    if "none" in all_reports["modes"]:
        base_rev = set(all_reports["modes"]["none"].get("solved_quad_ids_rev_topo") or [])
        base_topo = set(all_reports["modes"]["none"].get("solved_quad_ids_topo") or [])
        for msum in all_reports["modes"].values():
            m_rev = set(msum.get("solved_quad_ids_rev_topo") or [])
            m_topo = set(msum.get("solved_quad_ids_topo") or [])
            msum["solved_quad_retention_rev_topo_vs_none"] = round(len(m_rev & base_rev) / len(base_rev), 4) if base_rev else None
            msum["solved_quad_retention_topo_vs_none"] = round(len(m_topo & base_topo) / len(base_topo), 4) if base_topo else None

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(all_reports, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(all_reports, indent=2))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="16K-64K Symbol-Dense Code Q&A, 2x2 1-Char Flip & RULER (VT/CWE) KV Canary.")
    ap.add_argument("--dry-run", action="store_true", help="CPU-only self-test verifying density, bounds, twin symmetry, and scoring.")
    ap.add_argument("--model", help="Path to GGUF/HF model, or the model alias at --base-url (default alias: local).")
    ap.add_argument("--base-url", help="Optional existing rustymetal serve URL (skips spawning server).")
    ap.add_argument("--rustymetal-bin", help="Path to the serve binary (default: rustymetal on PATH).")
    ap.add_argument("--ctx-lengths", default="16384,32768,65536", help="Comma-separated context lengths (default: 16384,32768,65536).")
    ap.add_argument("--kv-quants", help=f"Modes to sweep from {','.join(KV_MODES)} (default: {','.join(DEFAULT_KV_MODES)}). With --base-url, require one mode matching that server.")
    ap.add_argument("--server-ctx-size", type=int, help="Override the spawned server context size when tokenization exceeds the estimate.")
    ap.add_argument("--kv-budget-tokens", type=int, help="Optional future --kv-budget-tokens cap.")
    ap.add_argument("--max-tokens", type=int)
    ap.add_argument("--seed", type=int, default=20261225)
    ap.add_argument("--out", type=Path, default=None, help="Output JSON report path.")
    args = ap.parse_args()
    spawn_flags = (args.server_ctx_size, args.kv_budget_tokens, args.rustymetal_bin)
    if args.dry_run and any(v is not None for v in (*spawn_flags, args.model, args.base_url, args.kv_quants, args.max_tokens)):
        ap.error("--dry-run cannot be combined with live server flags")
    if args.base_url is not None and any(v is not None for v in spawn_flags):
        ap.error("--base-url cannot be combined with --server-ctx-size, --kv-budget-tokens, or --rustymetal-bin")
    try:
        ctx_lengths = [int(x) for x in args.ctx_lengths.split(",")]
    except ValueError:
        ap.error("--ctx-lengths must be comma-separated integers")
    if any(n < 16384 or n > 65536 for n in ctx_lengths) or len(set(ctx_lengths)) != len(ctx_lengths):
        ap.error("--ctx-lengths must contain distinct values in [16384, 65536]")
    if args.dry_run:
        return run_dry_test(ctx_lengths, args.seed, args.out)
    if not args.model and not args.base_url:
        ap.error("--model or --base-url is required for live mode (or pass --dry-run)")
    modes = [m.strip() for m in args.kv_quants.split(",")] if args.kv_quants is not None else list(DEFAULT_KV_MODES)
    if any(m not in KV_MODES for m in modes) or len(set(modes)) != len(modes):
        ap.error(f"--kv-quants must contain distinct modes from {','.join(KV_MODES)}")
    if args.base_url and len(modes) != 1:
        ap.error("--base-url requires exactly one --kv-quants mode")
    if any(v is not None and v <= 0 for v in (args.max_tokens, args.server_ctx_size)) or (
        args.kv_budget_tokens is not None and args.kv_budget_tokens < 0
    ):
        ap.error("--max-tokens and --server-ctx-size must be positive and --kv-budget-tokens nonnegative")
    args.rustymetal_bin = "rustymetal" if args.rustymetal_bin is None else args.rustymetal_bin
    args.kv_budget_tokens = 0 if args.kv_budget_tokens is None else args.kv_budget_tokens
    args.max_tokens = 32 if args.max_tokens is None else args.max_tokens
    try:
        return run_live(args, ctx_lengths, modes)
    except (OSError, RuntimeError, ValueError) as exc:
        ap.exit(1, f"{ap.prog}: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
