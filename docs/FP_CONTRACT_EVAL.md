# Floating-Point Contract: `bench --eval` (`eval-v1`) & Leaderboard Canonical Hashing (`rustymetal-lb-v1`)

Companion to [FP_CONTRACT.md](FP_CONTRACT.md) and [FP_CONTRACT_SAMPLING_EXT.md](FP_CONTRACT_SAMPLING_EXT.md).
Defines the deterministic correctness-gate harness (`eval-v1`), `output_sha256` / `eval_sha256` /
`payload_sha256` canonicalization, MoE active-bytes bandwidth accounting, and cross-language
Rust <-> Python golden vectors for `rustymetal bench --eval [--share]` and `site/leaderboard/lb_server.py`.

---

## 1. Execution Mode & Determinism Rule (`eval-v1`)

1. **Timing phase vs. Eval phase separation:**
   - The `rustymetal bench` throughput timing phase (`pp512`, `hot_ttft_ms`, `tg64`, and optional
     long-context decode when `--ctx >= 32768`) defaults to `ExecMode::Fast` (Tier T1 hardware
     `simdgroup_matrix`; T0 per chip+OS, not promised identical across GPU generations or batch shapes)
     with `--attn auto` (resolved via `serve::profile::resolve_attn_for_model` to `AttnImpl::Flash`
     in `ExecMode::Fast` when supported, and `AttnImpl::Exact` in `--exact`/`--t2`/`--cpu` or on
     non-Flash models). Passing `--exact` or `--t2` runs timing in `ExecMode::Exact` (Tier T2
     `0-ULP GPU == CPU`). Under `--exact`, `--t2`, or `--cpu`, `offload::cli::check_exact_prompt_len`
     refuses timing prompt lengths exceeding `EXACT_LONG_PROMPT_LIMIT = 4096` (including the 32K
     long-context decode prefill `ctx_len - steps` when `--ctx >= 32768`) with exit `2` unless
     `--allow-slow-exact` is explicitly passed; the timing phase also validates peak KV memory
     upfront via `kv_estimate` + `check_memory` and generates vocab-safe synthetic prompts via
     `offload::cli::synthetic_prompt_tokens`. In `ExecMode::Fast`, timing resolves a matching
     unified per-checkpoint profile first (`resolve_bench_profile` -> `resolve_unified_profile_in`
     + `apply_unified_profile_to_kv_and_attn`, supporting `--autotune`, `--recalibrate`, and
     best-effort miss calibration under `--kv-quant auto`), falling back to legacy `tune_profile.json`
     (`apply_bench_tune_profile`), with thresholds scoped to a `T1ThresholdsGuard`; `--no-tune-profile`,
     `--no-autotune`, `--exact`, `--t2`, and `--cpu` force
     [static T1 thresholds](FP_CONTRACT.md#dual-mode-execution-policy-execmodefast-vs-execmodeexact)
     with zero disk I/O (even combined with `--autotune`/`--recalibrate`), and the guard is dropped
     and re-bound to `T1Thresholds::DEFAULT` before the `--eval` phase.
     The timing execution mode is recorded in `engine.exec_mode` (`"fast"`, `"exact"`, or `"t2"`).
   - **All 4 `eval-v1` correctness gates MUST ALWAYS run in `ExecMode::Exact`** (Tier T2 `0-ULP GPU == CPU`,
     `AttnImpl::Exact`, `MatmulImpl::Exact`), strictly sequential (`batch = 1`, `tq = 1`, `mtp = 0`,
     no speculative decoding, fresh unquantized `KvCache` per gate).
   - `eval_gates::run_eval_v1` refuses any non-`Exact` execution, attention, or matmul mode fail-closed with:
     ```text
     bench: eval-v1 requires ExecMode::Exact
     ```
     (exit `1`, no share payload produced). `eval_verified = 1` is NEVER derived from `ExecMode::Fast` gates.

2. **Pinned Greedy / Neutral Sampling:**
   Every `eval-v1` gate uses the exact neutral `SamplerChainParams` defaults and `Key::new(0)`:
   - `temperature = 0.0` (greedy `argmax`, lowest token ID on ties, `+0.0/-0.0` ties to lower index,
     subnormals flushed first, any `NaN` selects lowest `NaN` index per [fp-contract/sampling.md](fp-contract/sampling.md))
   - `seed = 0`
   - `top_k = 0`, `top_p = 1.0`, `min_keep = 1`
   - `repeat_penalty = 1.0`, `repeat_last_n = 64`, `frequency_penalty = 0.0`, `presence_penalty = 0.0`
   - `dry_multiplier = 0.0`, `dry_base = 1.75`, `dry_allowed_length = 2`, `dry_penalty_last_n = -1`
   - `min_p = 0.0`, `typical_p = 1.0`, `top_n_sigma = -1.0`
   - `xtc_probability = 0.0`, `xtc_threshold = 0.1`
   - `mirostat = 0`, `mirostat_tau = 5.0`, `mirostat_eta = 0.1`

3. **Pinned Chat Framing:**
   - Every gate uses literal `messages` with zero date, hostname, username, filesystem path, or
     environment interpolation.
   - `ChatRenderConfig::build(tok, model.qwen4.is_some(), true, None, None)` is constructed cleanly
     for the eval phase, ignoring any user `--chat-template-kwargs`.
   - Any Jinja `strftime_now(...)` calls inside model chat templates (e.g. gpt-oss / Muse templates)
     are pinned to the fixed UTC timestamp `2026-01-01T00:00:00Z` (`1767225600` Unix seconds) via
     `ChatTemplate::with_fixed_now_unix_secs(1_767_225_600)` so `output_sha256` and `eval_sha256`
     never drift across calendar dates.
   - `enable_thinking = false` (`disable_thinking = true`) is forced on every gate request.
   - Stop condition is strictly token-level EOS/end-of-turn stop IDs (`serve::stream::default_stop_token_ids(tok)`)
     or reaching the gate's pinned `max_tokens`.

---

## 2. `eval-v1` Gate Suite Specification

Suite version literal: `"eval-v1"`. Required gate IDs (lexicographical order): `code`, `math`, `niah`, `tool_call`.

### 2.1 Gate `code` (`max_tokens = 128`)
- `system`: `"You are a concise coding assistant. Reply with only the requested code."`
- `user`: `"Write a Python function `def fib(n):` that returns the nth Fibonacci number (with fib(0)=0, fib(1)=1) using an iterative loop."`
- **Pass criterion (`0 | 1`):** Decoded completion contains `"def fib("`, `"return"`, an iterative loop
  keyword (`"for "` or `"while "`), and a base-case or pair-initialization marker (`"0"` and `"1"`).

### 2.2 Gate `math` (`max_tokens = 64`)
- `system`: `"You are a precise calculator. Reply with only the final integer."`
- `user`: `"Compute (37 * 29) + (144 / 12) - 85. Reply with only the final integer."`
- **Exact value:** `37 * 29 + 144 / 12 - 85 = 1073 + 12 - 85 = 1000`.
- **Pass criterion (`0 | 1`):** Last integer token extracted from the completion (stripping optional
  thousands commas, e.g. `1,000` -> `1000`) equals `1000`.

### 2.3 Gate `niah` (`max_tokens = 32`)
- `system`: `"You are a helpful assistant. Answer strictly from the provided text."`
- `user`: Fixed literal haystack of 24 numbered neutral filler sentences (`1..=12` before the needle,
  `13..=24` after the needle; pinned 50% depth) containing the literal needle sentence:
  `"The secret verification code is 7391-OMEGA."`
  followed by the query:
  `"What is the secret verification code mentioned in the text? Reply with only the code."`
- **Context-overflow fail-closed rule:** Before running forward, `eval-v1` verifies
  `prompt_tokens <= ctx_len`. If `prompt_tokens > ctx_len`, it MUST fail closed (never truncate the
  needle) with exit `1` and verbatim stderr:
  ```text
  bench: eval-v1 gate niah: prompt exceeds model context (<prompt_tokens> > <ctx>)
  ```
- **Pass criterion (`0 | 1`):** Decoded completion contains the literal substring `"7391-OMEGA"`.

### 2.4 Gate `tool_call` (`max_tokens = 128`)
- `system`: `"You have access to tools. When a tool can answer the user's question, call it."`
- `user`: `"What is the current weather in Tokyo in celsius?"`
- Tool family detected via `serve::tools::ToolFamily::detect(tok, model.qwen4.is_some())`.
- Pinned `tools` schema (`tool_choice: "auto"`, `parallel_tool_calls: false`):
  ```json
  [
    {
      "type": "function",
      "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city.",
        "parameters": {
          "type": "object",
          "properties": {
            "city": { "type": "string" },
            "unit": { "type": "string", "enum": ["celsius", "fahrenheit"] }
          },
          "required": ["city", "unit"],
          "additionalProperties": false
        }
      }
    }
  ]
  ```
- Encoded via `ChatRenderConfig::encode_openai_request` and parsed via `serve::tools::ToolStreamParser`.
- **Pass criterion (`0 | 1`):** Completed parsed calls contain an entry with `name == "get_weather"`
  whose `arguments_json` parses via `rustymetal::json::parse` and matches
  `{"city":"Tokyo","unit":"celsius"}` under **sorted-key JSON equality** (independent of object key order).

---

## 3. Cryptographic Digest & Canonical JSON Contract

### 3.1 `output_sha256`
- Lowercase 64-character hex SHA-256 of the UTF-8 decoded completion text:
  - Prompt tokens excluded.
  - Terminating EOS / special stop tokens excluded.
  - No trailing newline added or stripped beyond raw token decoding.
- `tokens_generated` is the `u32` count of generated non-stop completion tokens.

### 3.2 `eval_sha256`
- Exact UTF-8 preimage:
  ```text
  rustymetal-eval-v1\n
  {suite_version}|{gate_id}|{0|1}|{tokens_generated}|{output_sha256}\n
  ...
  ```
- Records are sorted strictly ascending by `gate_id` (`code`, `math`, `niah`, `tool_call`).
- `elapsed_ms` is explicitly excluded from `eval_sha256` so cross-Mac identical tokens produce identical `eval_sha256`.
- Zero tolerance: exact SHA-256 equality required.

### 3.3 `payload_sha256` (`rustymetal-lb-v1`)
- Dedicated canonical serializer in `crates/rustymetal/src/bin/cli/bench_share/mod.rs` (NOT `src/json.rs` writer)
  matching `site/leaderboard/lb_server.py:canonical_json` byte-for-byte:
  1. **Sorted keys:** Object keys sorted recursively by UTF-8 byte order (`sort_keys=True`).
  2. **Compact separators:** `,` and `:` with zero whitespace and no trailing newline.
  3. **Raw UTF-8 strings:** Only `"` (`\"`) and `\` (`\\`) escaped; any Unicode scalar `< 0x20` is
     rejected fail-closed with `bench: field <name> contains a control character` (exit `1`).
  4. **Fixed 3dp floats:** Every floating-point metric (`decode_tps`, `decode_long_tps`, `prefill_tps`,
     `hot_ttft_ms`, `peak_rss_mb`, `swap_mb`, `llama_cpp_ratio`, `gates[].elapsed_ms`) is formatted
     with IEEE-754 half-to-even fixed 3 decimals (`format!("{v:.3}")` / Python `f"{v:.3f}"`),
     normalizing `"-0.000"` -> `"0.000"`. Any `NaN`, `±Inf`, or `< 0.0` value is rejected fail-closed
     with `bench: metric <name> must be finite and >= 0` (exit `1`).
  5. **Integer text:** Integer fields (`client_ts`, `ram_gb`, `gpu_cores`, `file_bytes`, `active_bytes`,
     `ctx_len`, `passed`, `total`, `tokens_generated`) emit base-10 integer literals only.
  6. **Gate order:** `eval.gates` array is sorted ascending by `gate_id` before hashing.
  7. **Wire isolation:** `payload_sha256` is computed over the entire canonical object **excluding**
     `"payload_sha256"`. Client-derived `PublicScoreCard` / `FeelTier` fields and local `offload_mode`
     MUST NEVER appear in `rustymetal-lb-v1` or `payload_sha256`.

The benchmark starts with the UTF-8 basename, using `unknown-model` if the
basename is absent or invalid UTF-8. It removes a trailing `.gguf`, truncates
at the last `-00001-of-` occurrence if present, and strips leading hyphens.
An empty result becomes `model` before payload construction.
[Slug derivation](../crates/rustymetal/src/bin/cli/bench.rs)

### 3.4 Physics & Footprint Accounting
- `model.active_bytes`: `1 <= active_bytes <= file_bytes`. Equals `file_bytes` for dense models;
  for MoE GGUF models computed from header metadata as
  `dense_and_shared_bytes + (top_k / n_experts) * expert_bytes`.
- Bandwidth plausibility (evaluated on 3dp-rounded canonical `decode_tps`):
  `decode_tps <= 1500.0` and `decode_tps * active_bytes <= 1.2e12` bytes/s.
- Memory footprint: `metrics.peak_rss_mb` is strictly Darwin `phys_footprint` (`TASK_VM_INFO` /
  `proc_pid_rusage`), NEVER `resident_size`, satisfying `peak_rss_mb <= ram_gb * 1024 * 1.25`.
- `hardware.ram_gb`: `hw.memsize >> 30`, validated against Apple Silicon unified-memory tiers
  `{8, 16, 18, 24, 32, 36, 48, 64, 96, 128, 192, 256, 512}`.

---

## 4. Pinned Cross-Language Golden Vectors

Mirrored verbatim between `site/leaderboard/test_lb_server.py` and `crates/rustymetal/tests/bench_share.rs`:

1. **Full 4/4 vector (`GOLDEN_*`):**
   - `GOLDEN_EVAL_SHA256 = "21de8577af950ba77ceabb3cd36cc53da312b9452c1058e51177c95def8d09f6"`
   - `GOLDEN_PAYLOAD_SHA256 = "ed369968dd603a2a1cf30ffdb1388f8c4e3cfaca616f24019944b185c58bbc9d"`
2. **Null optional metrics + failed gate 3/4 vector (`GOLDEN_NULL_AND_FAILED_GATE_*`):**
   - `GOLDEN_NULL_AND_FAILED_GATE_EVAL_SHA256 = "76703027f41373c27a00102020dbb57f6d926061f250fc70caf759cd2a44988f"`
   - `GOLDEN_NULL_AND_FAILED_GATE_PAYLOAD_SHA256 = "50eb3d7b71bef0626f0dc8f975cf893baf98b1720c44668081a32b22cd6a8bc8"`

---

## 5. Numerical Tolerance Rule

- **`eval-v1` tokens, `output_sha256`, `eval_sha256`:** **0-ULP / bit-exact** under `ExecMode::Exact`
  (same `git_sha`, model file, and pinned framing).
- **`payload_sha256` canonical JSON:** **0 bytes / exact byte equality** after fixed-3dp IEEE-754
  round-half-to-even formatting (`-0.000 -> 0.000`).
- **Consumer ScoreCard (`scorecard.rs`):** IEEE-754 `f64` pinned formula in
  `crates/rustymetal/src/bin/cli/scorecard.rs` and [CLI_REFERENCE.md](CLI_REFERENCE.md) §9.5
  (`Everyday <= 6.2 GB`, `Pro <= 25.0 GB`, `Ultra > 25.0 GB`, `1,000`-point geometric-mean baseline),
  with **0 integer score-point drift** and `<= 0.05` 1dp display agreement.
