# Serving modes, long-context benchmarks and tuning

Moved out of the README. How to pick `rustymetal serve` flags, with the measurements behind them ([flags](SERVE_REFERENCE.md), [README](../README.md)).

Measured on Apple M3 Ultra (`rustymetal serve --slots 2 --ctx-size 32768`, ~13.5k–14.1k prompt tokens, `temperature = 0.3`, `0-ULP` bit-exact GPU == CPU contract):

| Model & Checkpoint | Recommended `serve` Flags | Cold ~14k Prefill | Warm ~14k TTFT (Radix KV Hit) | ~14k `json_schema` Decode | ~14k Free-Form Prose Decode | Best Human Use Case |
|---|---|---|---|---|---|---|
| **Qwen4-35B-A3B** (`UD-Q6_K_XL`, 28.7 GiB) | `--mtp=3` *(default; keep `--attn exact`)* | **430–454 tok/s** (`30.1–31.8 s`) | **0.37–0.44 s** (`13,665` cached) | **58.6–64.6 tok/s** | **56.3 tok/s** | Highest quality 35B MoE coding, tool-calling agents, and structured 10-K / RAG extraction on 48 GB+ Macs (`+39%–67%` faster than `--no-mtp`). |
| **Qwen4-35B-A3B** (`UD-Q6_K_XL`, 28.7 GiB) | `--no-mtp` *(keep `--attn exact`)* | **454 tok/s** (`30.1 s`) | **0.37–0.38 s** (`13,665` cached) | **38.7–39.4 tok/s** *(0-ULP identical tokens to `--mtp=3`)* | **40.6 tok/s** | Very high-temperature (`temp >= 1.2`) creative prose where greedy draft acceptance drops, or `--adapter` LoRA serving. |
| **Gemma 4 26B-A4B** (`Q4_0`, 13.6 GiB) | `--attn flash` | **508–552 tok/s** (`25.6–27.8 s`) | **0.38–0.41 s** (`14,096` cached) | **46.7–86.7 tok/s** | **51.8 tok/s** | Interactive RAG, arbitrary prefix edits (stateless KV slices at any token), and high-throughput JSON/chat on 24–36 GB+ Macs. |
| **Inkling 2 Mini** (`Q8_0`, 24L → 48-slot looped MoE) | `--attn flash` | **150 tok/s** (`90.1 s`) | **0.68–0.83 s** (`13,468` cached) | **17.0–19.4 tok/s** | **16.3 tok/s** | Deep multi-pass looped reasoning per parameter and repeated queries over a cached document (`132×` faster warm TTFT; `3.8×` faster cold 10-K wall time than `llama.cpp`). |

**Practical rules of thumb when running `rustymetal serve`:**

1. **Always prefer `response_format: {"type": "json_schema", ...}` (or `strict: true` tools) over prompt-only `"please output JSON"`:**
   Structured decoding runs **up to 1.5× faster** than unconstrained prose while guaranteeing 100% schema-valid JSON. `rustymetal` applies grammar bitmasks directly in unified memory with **0 extra GPU dispatches**, caches compiled schemas across turns and slots via a SHA-256 `GrammarCache`, prunes non-competitive Gumbel draws in `0-ULP`, and batches deterministic schema-forced token chains (`": "`, required keys, closing braces) in a single forward pass without evaluating `lm_head` at intermediate forced tokens.
2. **Keep `--mtp=3` (default) on Qwen4 for JSON, tools, code, and normal chat (`temp <= 0.8`); pass `--no-mtp` only for ultra-high-temp prose or LoRA:**
   Qwen4's `blk.40` NextN/MTP head populates its 1-layer KV cache with zero prefill penalty (`430–454 tok/s`), coalesces verification state updates, and delivers **+39% to +67%** faster `0-ULP` lossless decoding (`56.3–64.6 tok/s` vs `38.7–40.6 tok/s`). Switch to `--no-mtp` only when sampling very high-entropy text (`temp >= 1.2`) where speculative acceptance falls, or when serving an `--adapter` LoRA (where MTP auto-disables).
3. **Use `--attn flash` for long context on every model *except* Qwen4 (`qwen4exp`):**
   Use `--attn flash` on Gemma 4, Inkling 2, Qwen2.5/3/3.5, Llama 3/4, Mixtral, and Phi-4 to eliminate `O(T^2)` attention score buffers. On **Qwen4**, leave the default `--attn exact`: Qwen4's lightning-indexer sparse attention (QSA) already restricts attention to a sparse block mask natively (and refuses `--attn flash`).
4. **How to get sub-second (`0.38–0.69 s`) warm TTFT on Stateless vs Hybrid/Recurrent models:**
   - **Stateless KV models (`Gemma 4`, `Qwen2.5/3`, `Llama 3/4`, `Mistral`, `Mixtral`, `Phi-4`):** Zero prompt engineering needed — `RadixPrefixCache` rewinds or imports the exact longest common token prefix across slots at any arbitrary token boundary.
   - **Hybrid / recurrent / looped models (`Qwen4`, `Qwen3.5`, `Inkling 2`, `GLM-5`):** Because recurrent `GatedDeltaNet`, N-gram PLE conv, and looped states cannot be sliced arbitrarily mid-chunk without a checkpoint, place shared RAG documents, filings, or codebase context in the **`system` message** (or mark the boundary with Anthropic `cache_control: {"type": "ephemeral"}` / OpenAI `cache_prefix_tokens`). `rustymetal serve` automatically snapshots the exact recurrent + MTP state at that boundary (plus multi-turn/retry body anchors and learned common prefixes) so every follow-up query across any slot skips prefill in **`19–50 ms`**.
5. **Tune cooperative prefill with `--profile`.**
   - Use `auto` for the geometry-based floor and the queue-dependent ramp. Use `interactive` to pin the floor or `batch` to pin the headroom-capped ceiling.
   - Use `desktop` for the smaller prefill chunk alongside streaming decode or `team` for the two-tile policy. `code` uses the same two-tile policy as `team` and adjusts the prefix and grammar caches.
   - Use `--coop-prefill-chunk N` to pin the chunk cap during decode. With `--metrics`, track piggybacked prompt tokens and verified-token stalls. [Profile sizing and counter definitions](SERVE_REFERENCE.md#serving-profiles)

## Multi-connection profile benchmarks (`scripts/bench_serve_profiles.py`)

`scripts/bench_serve_profiles.py` (with shared helpers in `scripts/serve_bench_lib.py` and offline stdlib tests in `scripts/test_bench_serve_profiles.py`) measures multi-connection serving profiles under four reproducible scenarios and writes `schema: "rustymetal-serve-profiles-v1"` JSON:

| Scenario | Concurrency & Shape | Primary Signals |
|---|---|---|
| `coding_swarm` | 4 streams sharing a calibrated prefix; wave 2 fires on wave-1 decode progress | SSE-delta TTFT/ITL p95, overlap, shared prompt-token reuse, `piggyback_*`, Slice 3 `radix_trunk_mma_*` |
| `best_of_n` | 8 concurrent streams over a 100% shared trunk with fixed distinct seeds & `temperature > 0` | Aggregate `usage.completion_tokens` tok/s, shared prompt-token reuse, Slice 3 `radix_trunk_mma_*` |
| `desktop_coexist` | Fresh slot pool: 1 foreground `stream: true` decode + 3 background prefill waves fired on foreground decode progress | Foreground SSE-delta ITL p50/p95/p99/max & stalls `> 30 ms` / `> 50 ms`, `piggyback_tile_capped_total` |
| `batch_etl` | 8 concurrent workers sharing a rubric prefix + unique documents | Aggregate `usage.completion_tokens` tok/s, TTFT p95, sampled process RSS |

**Methodology & telemetry rules:**

- **Separate revision vs. profile comparisons:** Run one pinned harness checkout (`harness_sha`) against independently commit-stamped server binaries (`--server-bin PATH --server-sha SHA`). Compare server revisions using a common profile (`--profile auto`); compare profiles (`desktop` vs `interactive`/`batch`) on the same server revision.
- **Guards (exit `2`):** Refuses dirty git trees (`--allow-dirty`), busy machines / active `rustymetal` or `llama-server` processes (`--skip-idle-check`), unknown `--scenarios`, missing `llama-server` under `--compare-llama-server`, and unverified binary stamps.
- **Measurement contract:** Client TTFT/ITL use `time.monotonic()` on visible non-empty SSE deltas; aggregate tok/s uses `usage.completion_tokens`; OpenAI `cached_tokens` is labeled `prompt_token_reuse_tokens` (distinct from Radix-only counters); `/metrics` reports before/after counter deltas with `null` (never `0`) when unavailable (including all `rustymetal:*` series under `--compare-llama-server`); sampled process RSS is kept separate from KV byte gauges. Pass `--require-radix-trunk-mma` on Slice 3 runs to fail closed if `radix_trunk_mma_dispatches_total == 0`.

```sh
# Profile A/B on Qwen3-8B (locked GPU)
python3 scripts/bench_serve_profiles.py --model qwen3-8b --profile desktop \
  --scenarios desktop_coexist,coding_swarm --out desktop.json

# Optional llama-server A/B using the identical SSE client contract
python3 scripts/bench_serve_profiles.py --model qwen3-8b --profile code \
  --scenarios coding_swarm,best_of_n --compare-llama-server --out code-vs-llama.json

# Offline stdlib test suite (0 GPU)
python3 -m unittest scripts/test_bench_serve_profiles.py
```
