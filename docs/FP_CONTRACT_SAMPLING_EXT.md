# Floating-Point Contract: Extended `llama.cpp`-Order Philox Sampler Chain

Companion to [FP_CONTRACT.md](FP_CONTRACT.md) ("Sampling") and [fp-contract/sampling.md](fp-contract/sampling.md).
Defines the stateful host-unified-memory `reference::sampler` pipeline (`SamplerChainParams`,
`DryBreakers`, `SamplerState`, `sample_token`) used by `rustymetal::random`, `rustymetal generate`, and
`rustymetal serve`.

Because both `Device::Gpu` (`MTLResourceStorageModeShared`) and `Device::Cpu` produce Tier T2
bit-identical `[1, V]` logits and run the exact same `reference::sampler` state machine using
exclusively `reference::ops`, `reference::math` (`exp_f32`, `log_f32`, `LOG2E`), `reference::fp::flush`,
`reference::reduce` (`argmax_row_f32`, `max_row_f32`, `tree`), `reference::norm::softmax_row`,
`reference::sort::sort_key`, and `reference::random` (`philox4x32`, `fold_in`, `uniform_from_bits`,
`gumbel_from_uniform`), **every seeded generation is 0-ULP bit-identical on GPU and CPU** when the
logits themselves are T2: under `ExecMode::Exact`. The production CLIs (`generate`, `serve`, `bench-*`,
`eval-ppl`, `long-context`) default to `ExecMode::Fast`, whose T1 kernels make GPU logits differ from the
CPU's by rounding, so pass `--exact` / `--t2` for end-to-end GPU == CPU token streams (`--cpu` implies
`--exact`). The sampler itself is the same function of its input row in both modes.

---

## 1. Parameters, Validation, and Mirostat v2 Scope

- **Core:**
  - `temperature: f32` (default `0.0` = greedy argmax after Stage 1–2 logit penalties/DRY; finite, `>= 0.0`).
  - `top_k: usize` (default `0` = disabled).
  - `top_p: f32` (default `1.0` = disabled; finite, in `[0.0, 1.0]`).
  - `min_keep: usize` (default `1`; clamped to `.max(1)` whenever stochastic filters run so at least one candidate survives).
- **Stage 1 Penalties:**
  - `repeat_last_n: i32` (default `64`; `0` = disabled, `< 0` = entire `history`).
  - `repeat_penalty: f32` (default `1.0` = disabled; finite, `fp::flush(repeat_penalty) > 0.0`).
  - `frequency_penalty: f32` (default `0.0` = disabled; finite).
  - `presence_penalty: f32` (default `0.0` = disabled; finite).
- **Stage 2 DRY ("Don't Repeat Yourself"):**
  - `dry_multiplier: f32` (default `0.0` = disabled; finite, `>= 0.0`).
  - `dry_base: f32` (default `1.75`; finite, `>= 1.0` when `dry_multiplier > 0.0`).
  - `dry_allowed_length: usize` (default `2`).
  - `dry_penalty_last_n: i32` (default `-1` = entire `history`; `0` = disabled).
  - `dry_sequence_breakers: Vec<String>` (default `["\n", ":", "\"", "*"]`; each entry `<= 40` Unicode scalar values; empty strings ignored).
- **Extended Distribution Filters (`mirostat == 0`):**
  - `top_n_sigma: f32` (default `-1.0`; `<= 0.0` = disabled; finite or `-inf`).
  - `typical_p: f32` (default `1.0` = disabled; finite, `fp::flush(typical_p) > 0.0` and `<= 1.0`).
  - `min_p: f32` (default `0.0` = disabled; finite, in `[0.0, 1.0]`).
  - `xtc_probability: f32` (default `0.0` = disabled; finite, in `[0.0, 1.0]`).
  - `xtc_threshold: f32` (default `0.1`; finite, in `[0.0, 1.0]`; `> 0.5` disables XTC).
- **Mirostat v2:**
  - `mirostat: u8` (`0` = disabled, `2` = Mirostat v2; **`1` (Mirostat v1) and any value not in `{0, 2}` are refused fail-closed (`Err`)**).
  - `mirostat_tau: f32` (default `5.0`; finite, `fp::flush(mirostat_tau) > 0.0` when `mirostat == 2`).
  - `mirostat_eta: f32` (default `0.1`; finite, `>= 0.0` when `mirostat == 2`).
  - `SamplerState::mirostat_mu` is initialised to `ops::mul(2.0, mirostat_tau)` and updated in place on each Mirostat v2 step.

---

## 2. Deterministic Per-Step Philox Subkey Derivation

At decode step `s: u32` (`0, 1, 2, ...`), let the step key be `k_step = root_key.fold_in(s)`
(`philox4x32([s, 0, 0, DOMAIN_FOLD], root_key)[0..2]`).

1. **Final Gumbel-max categorical draw (`mirostat == 0`):**
   Always uses **`k_step` directly**: vocabulary entry `i` uses word `i % 4` of
   `philox4x32([(i / 4) as u32, 0, 0, DOMAIN_BITS], k_step)`.
   **Backward seed-identity invariant:** whenever all extended stages (`repeat_penalty == 1.0`,
   `frequency_penalty == 0.0`, `presence_penalty == 0.0`, `dry_multiplier == 0.0`, `mirostat == 0`,
   `top_n_sigma <= 0.0`, `typical_p == 1.0`, `min_p == 0.0`, `xtc_probability == 0.0`) are at their
   defaults, `sample_token` produces **0-ULP bit-for-bit identical token IDs** to `random::sample`
   (`fp-contract/sampling.md`) at every step `s`.
2. **XTC uniform coin-flip draw:**
   Derived via an isolated `fold_in` domain tag `0x5854_4300` (`"XTC\0"`):
   `k_xtc = fold_in(k_step, 0x5854_4300)`,
   `u_xtc = uniform_from_bits(philox4x32([0, 0, 0, DOMAIN_BITS], k_xtc)[0])`.
   Because `k_xtc` is derived via `DOMAIN_FOLD` (`2`) from `k_step` while `categorical` draws from
   `k_step` in `DOMAIN_BITS` (`0`), enabling or disabling XTC never shifts the Gumbel noise assigned
   to surviving vocabulary indices, and the XTC draw is pinned across versions.
3. **Step index across grammar-forced tokens.** `s` is the number of completion tokens emitted so far
   (`completion_tokens` in `serve`), not the number of `lm_head` evaluations. When grammar masking
   leaves exactly one legal token, `serve` skips sampling for a run of such tokens
   ([FP_CONTRACT_GRAMMAR_MASK.md](FP_CONTRACT_GRAMMAR_MASK.md) §5, forced-token fast-forward), but each
   forced token still counts as one step: it is appended to `state.history` (Stage 1–2 windows), the
   grammar advances on it, `s` advances by one, and under Mirostat v2 `state.mirostat_mu` is updated
   by `ops::add(mu, ops::mul(eta, tau))` (the update a sampled token with surprise 0 would make,
   Stage 4 step 7). The next sampled token therefore uses the same `k_step = fold_in(root, s)`,
   history and `mu` as if every forced token had been sampled from its one-token distribution
   (`crates/rustymetal/src/serve/batch_step.rs`, `serve/radix.rs` `emit_verified_token`).
4. **Mirostat v2 uniform draw:**
   Derived via `fold_in` domain tag `0x4D49_5232` (`"MIR2"`):
   `k_miro2 = fold_in(k_step, 0x4D49_5232)`,
   `u_miro = uniform_from_bits(philox4x32([0, 0, 0, DOMAIN_BITS], k_miro2)[0])`.

---

## 3. Canonical Pipeline Order (Matching `llama.cpp` Default Chain)

Input: 1-D row `logits[0..V]` (`V >= 1`), widened to `f32` and flushed (`x[i] = fp::flush(logits[i])`).
- **`NaN` propagation:** `NaN` entries stay `NaN` through Stages 1–5: at `temperature == 0.0`,
  `argmax_row_f32` returns the lowest `NaN` index; when candidate filters run, `sort_key(-NaN) == u32::MAX`
  places `NaN` candidates last (so `top_k` or `top_p < 1.0` — whose `softmax_row` evaluates to `NaN`,
  keeping only `min_keep` top slots — drops trailing `NaN` entries identically to `fp-contract/sampling.md`),
  and any `NaN` surviving to the final draw returns the lowest surviving `NaN` vocabulary index.

### Stage 1 — Repetition, Frequency, and Presence Penalties

Active iff `repeat_last_n != 0 && (repeat_penalty != 1.0 || frequency_penalty != 0.0 || presence_penalty != 0.0)`
and `!state.history.is_empty()`.

1. Window `W` is the trailing `min(history.len(), eff_n)` tokens of `state.history` (`eff_n = history.len()`
   when `repeat_last_n < 0`, else `repeat_last_n as usize`).
2. Count occurrences `c = count[tok] > 0` for `tok in W` with `(tok as usize) < V`.
3. For each penalized `tok`:
   - `l = if x[tok] <= 0.0 { ops::mul(x[tok], repeat_penalty) } else { ops::div(x[tok], repeat_penalty) }`.
   - `x[tok] = ops::sub(l, ops::add(ops::mul(c as f32, frequency_penalty), presence_penalty))`.

### Stage 2 — DRY ("Don't Repeat Yourself")

- **Vocabulary precomputation (`DryBreakers`):**
  For each non-empty breaker string `b` (`b.chars().count() <= 40`) and token `id in 0..V`:
  let `word` be the UTF-8 decoded piece of `[id]` (`skip_special_tokens = true`).
  - If `word.contains(b)`: mark `id` as a single-token breaker (`tail = []`).
  - Else for each non-empty UTF-8 suffix `word[pos..]` (`0 <= pos < word.len()`, `word.len() - pos < b.len()`) such
    that `b.starts_with(&word[pos..])`, tokenize `&b[word.len() - pos..]` (`add_special = false`); if
    the resulting `tail` has `1 <= tail.len() <= 20`, record `(id, tail)` (deduplicated).
- **Per-step penalty:** Active iff `dry_multiplier > 0.0 && dry_base >= 1.0 && dry_penalty_last_n != 0`.
  1. Window `H` is the trailing `L = min(history.len(), eff_n)` tokens; return if `L <= dry_allowed_length`.
     Define reversed history `rev[k] = H[L - 1 - k]` for `0 <= k < L`.
  2. **Breaker horizon `rep_limit`:** Initialise `rep_limit = L`. For `i in 0..L`:
     - Find largest `seq_len: isize` (`0` if `is_single(rev[i])`, or `tail.len() as isize` for any
       recorded `tail` of `rev[i]` with `tail.len() <= i` and `tail[off] == rev[i - 1 - off]` for all
       `0 <= off < tail.len()`).
     - If found, set `rep_limit = i - (seq_len as usize)` and `break`.
     If `rep_limit < dry_allowed_length`, return.
  3. **Reverse Z-algorithm:** Compute `z[1..L]` on `rev[0..L]` (`z[k]` = longest common prefix of
     `rev[0..L - k]` and `rev[k..L]`). For `k in 1..L`, let `rep = z[k].min(rep_limit)`:
     if `rep >= dry_allowed_length`, update `max_rep[rev[k - 1]] = max_rep[rev[k - 1]].max(rep)`.
  4. **Logit subtraction:** Define `FLOAT_MAX_LOG = 88.722_83_f32`; if `dry_base > 1.000_001`,
     `max_exp = (ops::div(FLOAT_MAX_LOG, log_f32(dry_base))) as usize`, else `max_exp = 0`.
     For each `(tok, rep)` in `max_rep` with `(tok as usize) < V` and `!is_single(tok)`:
     - `exp_n = rep - dry_allowed_length`;
       if `max_exp > 0 && exp_n > max_exp` then `exp_n = max_exp`.
     - `pow = if dry_base == 1.0 || exp_n == 0 { 1.0 } else { exp_f32(ops::mul(exp_n as f32, log_f32(dry_base))) }`.
     - `x[tok] = ops::sub(x[tok], ops::mul(dry_multiplier, pow))`.

### Stage 3 — Greedy Short-Circuit (`temperature == 0.0`)

If `temperature == 0.0`, return `argmax_row_f32(&x)`.

### Stage 4 — Mirostat v2 Branch (`mirostat == 2`)

(Grammar-forced tokens skip this stage but still update `mu`: §2 item 3.)

0. If any entry `x[i]` is `NaN`, return the lowest vocabulary index `i` with `x[i].is_nan()` without
   updating `state.mirostat_mu`.
1. If `temperature != 1.0`, `x[i] = ops::div(x[i], temperature)` for `i in 0..V`.
2. Sort `0..V` descending by `(sort_key(-x[i]), i)` -> `order[0..V]`, `xs[j] = x[order[j]]`.
3. `p = softmax_row(&xs)`.
4. Find first `j in 0..V` where `!(p[j] > 0.0)` or `ops::mul(-log_f32(p[j]), LOG2E) > state.mirostat_mu`
   (if none, `j = V`); set `k = j.clamp(1, V)`.
5. `p_k = softmax_row(&xs[..k])`.
6. Draw `u_miro`; accumulate `acc = ops::add(acc, p_k[j])` from `+0.0` for `j in 0..k` and pick the
   first `idx` with `acc > u_miro` (else `k - 1`).
7. If `p_k[idx] > 0.0`, `surprise = ops::mul(-log_f32(p_k[idx]), LOG2E)` and
   `state.mirostat_mu = ops::sub(state.mirostat_mu, ops::mul(mirostat_eta, ops::sub(surprise, mirostat_tau)))`.
8. Return `order[idx]`.

### Stage 5 — Standard Filter Chain (`mirostat == 0`)

1. **`top_n_sigma` (`top_n_sigma > 0.0`):**
   - Pass 1 over `i in 0..V` where `x[i].is_finite()`: track `max_l` (from `-inf`, `if x[i] > max_l`),
     `sum_f = ops::add(sum_f, x[i])` (from `+0.0`), and `count += 1`.
   - If `count > 1`: `mean = ops::div(sum_f, count as f32)`; Pass 2 over finite `x[i]`:
     `d = ops::sub(x[i], mean)`, `sum_sq = ops::fma(d, d, sum_sq)`;
     `std = ops::sqrt(ops::div(sum_sq, count as f32))`;
     `thresh = ops::sub(max_l, ops::mul(top_n_sigma, std))`;
     for `i in 0..V`, if `x[i] < thresh` set `x[i] = -inf`.
2. **Temperature scaling:** `x[i] = ops::div(x[i], temperature)` for `i in 0..V`.
3. **Candidate sort & filters** (skipped when `!k_on && typical_p >= 1.0 && top_p >= 1.0 && min_p <= 0.0 && (xtc_probability <= 0.0 || xtc_threshold > 0.5)`):
   Let `min_keep = params.min_keep.max(1).min(V)`.
   Sort `0..V` descending by `(sort_key(-x[i]), i)` -> active candidates `cands: Vec<(u32, f32)>`
   retaining entries with `logit != -inf` (including `NaN`, which sorts last under `sort_key`),
   padded from the sorted `-inf` prefix if needed so `cands.len() >= min_keep`.
   - **`top_k` (`1 <= top_k < cands.len()`):** `cands.truncate(top_k.max(min_keep))`.
   - **`typical_p` (`typical_p < 1.0 && cands.len() > min_keep`):**
     - `xs`: logits of `cands`; `p = softmax_row(&xs)`.
     - If `p[0].is_nan()`, `cands.truncate(min_keep)`. Else:
       - Entropy `h`: sequential `j in 0..p.len()`: if `p[j] > 0.0`, `h = ops::add(h, ops::mul(-p[j], log_f32(p[j])))`.
       - Shifted scores `d[j] = if p[j] > 0.0 { ops::sub(-log_f32(p[j]), h).abs() } else { +inf }`.
       - Sort indices `0..p.len()` ascending by `(sort_key(d[j]), j)` (tie-breaking by descending-logit rank `j`, which already breaks ties by ascending token ID).
       - Accumulate `cum = ops::add(cum, p[ord[pos]])` from `+0.0`; let `keep_n` be the smallest `pos + 1 >= min_keep` with `cum > typical_p` (or `p.len()` if never reached).
       - Mark `ord[0..keep_n]` kept and filter `cands` in place (preserving original descending-logit order!).
   - **`top_p` (`top_p < 1.0 && cands.len() > min_keep`):**
     - `xs`: logits of `cands`; `p = softmax_row(&xs)`.
     - Sequential `acc` from `+0.0`: keep index `0` unconditionally (`e_0 = -inf < top_p`), and for `j >= 1` keep while `j < min_keep || prev_acc < top_p` (`prev_acc = c_{j - 1}`).
     - Because `softmax_row(&xs)` over finite prefix `cands` produces identical bits to `softmax_row` over `xs` right-padded with `-inf` to length `V` (`exp_f32(-inf - m) == +0.0` and `ops::add(a, +0.0) == a` in the 256-lane `reduce::tree`), this matches `fp-contract/sampling.md` bit-for-bit!
   - **`min_p` (`min_p > 0.0 && cands.len() > min_keep`):**
     - If `min_p >= 1.0`: keep `j < min_keep || cands[j].1 >= cands[0].1` (ties with max logit survive if `cands[0].1` is finite).
     - Else if `cands[0].1.is_finite()`: `min_logit = ops::add(cands[0].1, log_f32(min_p))`; keep `j < min_keep || cands[j].1 >= min_logit`.
     - Else (`cands[0].1 == +inf` or `-inf`): keep `j < min_keep || cands[j].1 == cands[0].1`.
   - **`XTC` (`xtc_probability > 0.0 && xtc_threshold <= 0.5 && cands.len() >= 2`):**
     - Draw `u_xtc`; if `u_xtc <= xtc_probability`:
       - `xs`: logits of `cands`; `p = softmax_row(&xs)`.
       - Let `above = p.iter().take_while(|&&pj| pj >= xtc_threshold).count()`.
       - If `above >= 2`: let `remove = (above - 1).min(cands.len() - min_keep)`; if `remove > 0`, `cands.drain(0..remove)` (removing all above-threshold tokens except the lowest-ranked above-threshold token!).
4. **Sparse Philox Gumbel-max draw (`k_step`):**
   - Over surviving candidates (or all `i in 0..V` with `x[i] > -inf` when filters were skipped), in ascending vocabulary-index `id` order:
     compute `g = gumbel_from_uniform(uniform_from_bits(philox4x32([id / 4, 0, 0, DOMAIN_BITS], k_step)[(id % 4) as usize]))`
     (caching the 4-word Philox block for `id / 4`) and `score = ops::add(logit, g)`.
   - Pick `(best_score, best_id)` with strict `score > best_score` (lowest `id` wins exact ties; if every candidate has `logit == -inf`, return `0`, matching `fp-contract/sampling.md` line 33).
   - **Pruning (same result, fewer Philox calls).** The implementation first scores the
     maximum-logit candidate `m` (`best_floor = ops::add(x[m], g_m)`), then scans in ascending `id`
     and skips every candidate with `ops::add(logit, GUMBEL_MAX_UPPER) < best_floor`, raising
     `best_floor` whenever a scored candidate beats it. `GUMBEL_MAX_UPPER = 16.7` is a strict upper
     bound on `gumbel_from_uniform(uniform_from_bits(b))` over all `2^23` grid points (maximum
     16.635532, checked exhaustively in `reference::random` tests). Because `ops::add` is monotone, a
     skipped candidate's score satisfies `score <= add(logit, 16.7) < best_floor <= best_score`: it is
     strictly below a score that is actually reached (`m`'s own, or a later better one), so it can
     neither win nor tie, and the returned id is exactly the full scan's. `NaN` logits are never
     skipped (the comparison is false). Code: `reference::sampler` (`gumbel_max_from_max`) and
     `reference::sampler_sparse`.

### GPU fast path for basic parameters

`rustymetal::random::sample_chain` does not read the row back to the host when
`SamplerChainParams::is_basic()` holds (no history-based penalty or DRY, `min_keep <= 1`, `mirostat == 0`,
`top_n_sigma <= 0`, `typical_p >= 1`, `min_p <= 0`, XTC off) and the logits are on `Device::Gpu` with
`V <= kernels::MAX_ROW`: it runs the GPU `random::sample` (temperature, `top_k`, `top_p`;
[fp-contract/sampling.md](fp-contract/sampling.md)) with the same `k_step` and returns its token. By the
seed-identity invariant of §2 item 1 this is the token `sample_token` would return. `serve` also batches
this path across slots without a grammar, `logit_bias` or logprobs (`serve::batch_sample`, one `eval` for all
of them). On `Device::Cpu`, or with any extended stage active, the host chain above runs.

## 4. MTP depth and draft head in serve

An external draft sets MTP depth to zero. Single-model `serve` rejects a positive
configured MTP depth with an external draft at the CLI and listener entry points.
Cached MTP settings are skipped when an external draft is selected.
[Startup tune profile rules](SERVE_TUNING.md#tier-t1-tune-profile)

### Per-request depth controller

Single-slot and batched MTP and sidecar serving use the same controller (`bounded_depth_cap` / `effective_depth_with_cap`). Each request has its own cap: zero when `ctx_len > max_ctx`, `active_slots > max_slots`, or `max_ctx == 0`; otherwise the minimum of the configured depth (bounded by `MTP_MAX_EWMA_DEPTH = 8`, or `4` in `ewma_depth_cap`), the model head's maximum (and `SpecConfig::draft_max` for inline MTP in serve), and these context and concurrency limits. The default live-slot ceiling is `max_slots = 8` (overridable by `spec_max_slots` or startup headroom resolution).
The context length is the slot's cached token count. Concurrency counts active engine slots,
including the current slot on a single-slot fallback. The remaining output budget and cache
chunk limits can reduce or skip a draft further.

| Cached tokens | Context cap | Active slots | Concurrency cap |
|---|---:|---|---:|
| 0–32,767 | 8 (4 in `ewma_depth_cap`) | 1 | 8 (4 in `ewma_depth_cap`) |
| 32,768–65,535 | 3 | 2 | 3 |
| 65,536–131,071 | 2 | 3–4 | 2 |
| 131,072 and above | 1 | 5..=`max_slots` | 1 |
| `> max_ctx` | 0 | `> max_slots` | 0 |

- From a verify step with `p > 0` proposals and an accepted prefix of length `a`, the
  first `min(a, p, 8)` depths observe `1.0` and the next depth observes `0.0` if
  `a < p` and `a < 8` (`MTP_MAX_EWMA_DEPTH = 8`). Deeper slots are right-censored and retain their prior counters and
  estimates. Each observed depth starts at its first observation and thereafter updates
  in `f32` as `0.125 * observation + (1.0 - 0.125) * previous`. The separate rolling
  acceptance EMA starts at `accepted / proposed` and uses weights `0.10` and `0.90`.
- A zero cap returns zero. Otherwise the first 16 MTP verify steps use the current cap.
  After warmup, with dwell satisfied, the controller can drop to zero when the rolling
  EMA is strictly below `--mtp-min-accept` (default `0.12`) and the first-depth EMA is
  either absent or strictly below it. A NaN threshold or EMA immediately selects the
  zero-depth backoff and its one-token probe schedule.
- After warmup and subject to dwell, eight reached observations with an EMA below `0.25`
  at any enabled depth reduce the effective depth by one. Eight reached observations with
  an EMA above `0.25 * 1.15` at the next depth can raise it by one. A rise from zero
  also requires a first-depth EMA at least `--mtp-min-accept`. The inclusive band
  between the two depth thresholds resets both streaks.
- A depth transition starts a 32-step dwell. The step counter advances on an MTP verify
  or a recorded undrafted step. At nonzero depth below cap, a periodic probe can try one
  extra token after 32 steps since the previous probe or transition. At zero depth,
  the controller probes with one token after 32 undrafted steps, subject to a positive cap.

[Controller](../crates/rustymetal/src/mtp/policy.rs) ·
[Single-slot path](../crates/rustymetal/src/serve/radix/mtp_step.rs) ·
[Batched path](../crates/rustymetal/src/serve/batch_step.rs)

### RMVF v1 and draft projection

- The table starts with a 48-byte header. Bytes 0–7 are `RMVF\0\0\0\x01`, bytes 8–11
  hold a little-endian `u32` model vocabulary size, bytes 12–43 hold the 32-byte tokenizer
  vocabulary fingerprint, and bytes 44–47 hold a little-endian `u32` token count. Exactly
  that many little-endian `u32` token IDs follow in selection order. The parser requires a
  nonzero count at most the model vocabulary size and distinct in-range IDs. It checks the
  header, exact file length, vocabulary size, and fingerprint before gathering. File metadata
  on the opened descriptor must identify a regular file. The limit is 16 MiB and the read
  takes at most one byte beyond it to detect growth.
- The vocabulary fingerprint is SHA-256 over the length-prefixed bytes of
  `rustymetal.rmvf.tokenizer.v1`, the tokenizer vocabulary size as little-endian `u64`,
  then entries in ascending token ID order. Each entry is a one-byte presence marker
  (`0` absent, `1` present), followed for present entries by the length-prefixed token
  bytes. Each length prefix is a little-endian `u64` byte count.
- The first `min(count, blocks * 64)` IDs select rows in table order. Qwen4 and NemoChonk gather
  from the model LM head. DeepSeek2 and GLM-5 gather from the first MTP block's head projection
  when present, otherwise from the model LM head. The gather materializes dense or packed
  quantized planes and optional biases once, without dequantizing or requantizing weights.
- On eligible greedy draft rows, argmax runs over the projected subset and the index maps
  back through the selected token IDs. Positive or non-finite temperature and
  `DraftMaskPlan::Multiple` route to full draft logits. Forced tokens skip logits, and
  grammar dead ends end drafting. Batched Qwen4 routes eligible rows between full and
  pruned projections inside the same draft step. Target verification still runs the full
  main model and target sampler. Exact mode gives seeded parity with single-token decode.
  Fast mode can use different numerical schedules for single-row and multi-row forwards.
  Where `--mtp-p-min` applies, the top-1 probability uses the actual draft row, including
  the subset projection when selected.

[RMVF loader and gather](../crates/rustymetal/src/mtp/pruned_head.rs) ·
[Draft mask and token selection](../crates/rustymetal/src/mtp.rs) ·
[Batched Qwen4 proposals](../crates/rustymetal/src/qwen4/mtp_batch/propose.rs)

## 5. MTP depth in generate

Qwen4, DeepSeek2, GLM-5, and NemoChonk use the single-request rolling acceptance ladder in
`generate`. The CLI and threshold-aware generation APIs require
`--mtp-min-accept` in `[0, 1]`. The default is `0.12`.

- For a nonempty draft with `p` proposals and an accepted prefix of length `a`,
  the first observation is `a as f32 / p as f32`. Each subsequent verify
  updates the rolling EMA as `0.10 * observation + 0.90 * previous` in `f32`.
  Recording a verify resets the undrafted-token count.
- A zero configured cap returns zero. The first 16 verify steps use the cap.
  After warmup, a rolling rate below the threshold selects zero depth and
  probes with one token after 32 undrafted tokens. A NaN rate in the ladder
  takes the same backoff branch.
- At or above the threshold, `rate >= 0.45` selects the cap,
  `rate >= 0.25` selects `min(cap, 2)`, and lower rates select 1.
  An absent rate selects the cap. The generation loop also applies its
  architecture's cache and output limits.

[Rolling acceptance policy](../crates/rustymetal/src/mtp/policy.rs) ·
[Generation dispatch](../crates/rustymetal/src/mtp/generate.rs) ·
[Qwen4 generation loop](../crates/rustymetal/src/qwen4/mtp.rs)

## 6. Sidecar draft heads

Sidecar artifacts use `general.architecture = "rustymetal.draft_head"` (safetensors directory or
GGUF). Loading refuses Hadamard-folded sidecar GGUFs (`prism.hadamard.version`), validates
exact metadata matches for `target_arch`, `target_hidden_size`, `vocab_size_unpadded`,
`tokenizer_sha256`, and `activation` (`geglu` or `swiglu`), and requires valid mixer geometry
with `head_dim * kv_heads < 1024` (bounding the 1,024-position BF16 draft KV ring below 4 MiB
per slot). When the target has an active adapter with a saved `lm_head`, `adapter_saved_digest`
must match (fail-closed refusal); mismatched `adapter_digest` or `wsp_patch_digest` warns once
on stderr. Target validation (`SidecarDraftHead::validate_target`) refuses Qwen4, NemoChonk,
multi-stream-`hnorm` GLM-5 MTP models, targets without `arch_caps().spec.supports_spec_verify`,
`--kv-window`, and Dynamic NTK RoPE.

Each draft transition normalizes the target's final hidden row and the current
token embedding independently (unit-weight RMSNorm, `eps = 1e-5`), concatenates them in that order, and projects
them through a bias-free fusion (`fc_fuse.weight`). The Gemma 4 embedding scale (`sqrt(hidden_size)`) precedes fusion
normalization. The draft decoder uses causal grouped-query attention over its
latest 1,024 positions, a gated feed-forward block (`geglu` tanh-GELU or `swiglu`), final RMS normalization (`draft_norm.weight`), and an optional projection (`proj_out.weight`) when `draft_hidden_size != target_hidden_size`.
Draft logits use the target vocabulary projection and its logit postprocessing (with any thread-local adapter override suppressed via `without_adapter_override`).
When selecting from an RMVF shortlist (auto-loaded in `256`-block mode when `mtp_vocab_freq.bin` sits beside the artifact unless overridden), the vocabulary slice is applied to the
token IDs at load time and omitted from logit postprocessing.

Target verification uses the same adapter, patched weights, sampler and
grammar as ordinary decoding. Draft proposals cannot commit target state.
Verified greedy token IDs and rejected-tail Inkling 2 shortconv windows match
ordinary decoding exactly (0 ULP) with matched T2 target attention and matmul
schedules, KV format, and sampler state. GPU Fast target execution can choose
schedules based on query count. For example, Muse can fuse the gated projection
in one-row decode and use separate operations in multi-row verification.
Restoring a shortconv boundary copies the window immediately after the last
committed token for each virtual slot (`KvCache::commit_inkling2_speculative` / `truncate_inkling2_speculative`).

Speculation steps aside above the resolved context or live-slot limit (`max_ctx`, `max_slots`). Within
the limits a single active slot below 32K can use up to eight configured draft
tokens (four by default; `generate` caps `--draft-k` / `--draft-max` at 7, `serve` accepts up to 16 and caps effective EWMA depth at 8). Context caps fall to 3, 2 and 1 at 32K, 64K and 128K.
Concurrency caps fall to 3, 2 and 1 at two, three and five active slots.
The per-depth acceptance controller can reduce the proposed depth further.

For distillation (`draft-train`, `ExecMode::Exact`), layout width is `d` when `d < 256` and
`(min(d, 2048) / 256) * 256` otherwise (`ffn = 2 * width`, `heads = width / 128` or `1`,
`kv_heads = 1`, `geglu = target.gemma4.is_some()`). Each step runs a two-step unrolled forward
(`h1` from target hidden rows, `h2` from `h1` plus centered uniform noise scaled by
`0.05 * (step + 1) / steps`) and averages the two losses. In each step loss, normalized teacher
top-K probabilities supervise the full student softmax (`KL(P_teacher_topK || Q_student_full)`).
The logit cotangent subtracts the sparse teacher distribution from the full student probabilities
in F32 (see [F32 residual contract](FP_CONTRACT_GGUF_F32_RESIDUAL.md#3-scope-inference-only-fail-closed-training--merge)
for dense output-head dtype narrowing). At most 128 rows are materialized per loss tile and the
dense scatter plane is bounded by 128 MiB (`LOSS_CHUNK_ROWS = 128`, `LOSS_BYTES = 128 MiB`). The
trainer adds mean Smooth-L1 feature loss (delta `1.0`) and checks finite loss and gradient norm
before advancing AdamW (`weight_decay = 0.0`), discarding non-finite steps without mutating
parameters or optimizer state.

[Sidecar model](../crates/rustymetal/src/mtp/sidecar/model.rs) ·
[Sidecar verification](../crates/rustymetal/src/mtp/sidecar/verify.rs) ·
[Sidecar distillation](../crates/rustymetal/src/mtp/sidecar/train.rs) ·
[Sparse top-K KL & AdamW](../crates/rustymetal/src/lora/draft_train.rs) ·
[Artifact loader](../crates/rustymetal/src/nn/draft_checkpoint.rs) ·
[GGUF/safetensors writer](../crates/rustymetal/src/hf_to_gguf/draft_head.rs)
