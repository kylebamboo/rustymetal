#!/usr/bin/env python3
"""Run the architecture-diverse KV speed matrix and optionally score a local corpus."""

import argparse
import json
import os
from pathlib import Path

from bench_matrix import ROOT, RX, result_fields, timed

MLA_TOP_K_PAGES = 256  # Select roughly half of the sealed 64-token pages at 32K.

MODELS = {
    "qwen3-q6k": ("Qwen3-8B-GGUF/Qwen3-8B-Q6_K.gguf", ("none", "q8", "tq4"), (None,)),
    "qwen3-q4km": ("Qwen3-8B-GGUF/Qwen3-8B-Q4_K_M.gguf", ("none", "q8", "tq4"), (None,)),
    "glm47-flash": ("GLM-4.7-Flash-GGUF/GLM-4.7-Flash-UD-Q4_K_XL.gguf", ("none", "mla-dyadic"), (None,)),
    "qwen35-08b": ("Qwen3.5-0.8B", ("none", "q8", "tq-k3v2"), (None,)),
    "nemochonk": (None, ("none",), (None,)),
    "gemma4": ("Gemma-4-GGUF/gemma-4-26B-A4B-it-Q4_0.gguf", ("none", "tq4"), (None,)),
    "nanbeige": (None, ("none", "q8"), (1, 4)),
}


def plan(cells, checkpoints, model_root):
    for cell in cells:
        default, modes, depths = MODELS[cell]
        path = checkpoints.get(cell, model_root / default if default else None)
        for depth in depths:
            for mode in modes:
                yield {
                    "cell": cell,
                    "path": str(path) if path is not None else None,
                    "mode": mode,
                    "loop_passes": depth,
                    "status": "ready" if path is not None and path.exists() else "missing-checkpoint",
                }


def arm_flags(row):
    mode = row["mode"]
    flags = ["--kv-quant", "none" if mode == "mla-dyadic" else mode]
    if mode == "mla-dyadic":
        flags += ["--kv-sparse-top-k", str(MLA_TOP_K_PAGES)]
    if row["loop_passes"] is not None:
        flags += ["--loop-passes", str(row["loop_passes"])]
    return flags


def run_arm(row, args):
    depth = str(args.context)
    flags = arm_flags(row)
    cmd = [args.bench_bin, row["path"], "--prefill", "512", "--decode", depth,
           "--chunk", "512", "--steps", str(args.steps), "--reps", str(args.reps),
           "--phase-metrics", "--profile", *flags]
    row["argv"] = cmd
    stdout, footprint = timed(cmd)
    results = [fields for line in stdout.splitlines() if (fields := result_fields(line))]
    expected = flags[1]
    resolved = next((fields for fields in results if fields["kind"] == "kv_config"), {})
    measured = sum(fields["kind"] == "tg" and fields["ctx"] == depth for fields in results)
    expected_dyadic = str(MLA_TOP_K_PAGES) if row["mode"] == "mla-dyadic" else "0"
    expected_loops = str(row["loop_passes"] or 0)
    if (resolved.get("kv_quant") != expected or resolved.get("dyadic_top_k") != expected_dyadic
            or resolved.get("loop_passes") != expected_loops or measured != args.reps):
        raise ValueError(f"requested {expected} at {depth} for {args.reps} repetitions, got {resolved} and {measured} results")
    row.update(status="measured", results=results, footprint_gb=footprint, profile=[
        line for line in stdout.splitlines() if line.startswith("PROFILE")
    ])
    if row["mode"] == "mla-dyadic":
        decode = f"PROFILE tg ctx={depth} "
        if not any(line.startswith((decode + "t1_mla_dyadic_attn ", decode + "t1_mla_dyadic_attend "))
                   for line in row["profile"]):
            row.update(status="dispatch-error", error="Decode profile did not confirm dyadic MLA attention")
            return
    if args.corpus and row["mode"] != "none":
        cmd = [args.quality_bin, row["path"], str(args.corpus), depth, "--fast", "--new", "0", "--json",
               "--decision-tokens", "--tail-start", str(max(0, args.context - 4096)),
               "--decode-after", str(max(0, args.context - 64)), *flags]
        row["quality_argv"] = cmd
        try:
            stdout, _ = timed(cmd)
            quality = json.loads(next(line for line in reversed(stdout.splitlines()) if line.startswith("{")))
            if quality["text_tokens"] != args.context:
                raise ValueError(f"corpus yielded {quality['text_tokens']} tokens, expected {depth}")
            row["quality"] = quality
        except (SystemExit, OSError, ValueError, KeyError, StopIteration) as error:
            row.update(status="quality-error", quality_error=str(error))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cell", action="append", choices=MODELS)
    parser.add_argument("--checkpoint", action="append", default=[], metavar="CELL=PATH")
    parser.add_argument("--model-root", type=Path, default=Path.home() / "models")
    parser.add_argument("--bench-bin", default=RX)
    parser.add_argument("--quality-bin", default=os.path.join(ROOT, "target/release/examples/kv_quality"))
    parser.add_argument("--context", type=int, default=32768)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--corpus", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args()
    if min(args.context, args.steps, args.reps) < 1:
        parser.error("context, steps and reps must be positive")
    if args.corpus and not args.corpus.is_file():
        parser.error("corpus must be a readable local file")
    checkpoints = {}
    for override in args.checkpoint:
        cell, _, value = override.partition("=")
        if cell not in MODELS or not value:
            parser.error(f"invalid checkpoint override {override!r}")
        checkpoints[cell] = Path(value).expanduser()
    rows = list(plan(dict.fromkeys(args.cell or MODELS), checkpoints, args.model_root))
    args.out.parent.mkdir(parents=True, exist_ok=True)

    def save():
        temp = args.out.with_suffix(args.out.suffix + ".partial")
        temp.write_text(json.dumps({"context": args.context, "rows": rows}, indent=2) + "\n")
        temp.replace(args.out)

    save()
    if args.plan:
        return 0
    for row in rows:
        if row["status"] == "ready":
            try:
                run_arm(row, args)
            except (SystemExit, OSError, ValueError) as error:
                row.update(status="benchmark-error", error=str(error))
            save()
        print(row["cell"], row["loop_passes"], row["mode"], row["status"], flush=True)
    return int(any(row["status"].endswith("-error") for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
