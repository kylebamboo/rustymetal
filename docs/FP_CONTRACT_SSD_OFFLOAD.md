# Floating-Point Contract — SSD Offloading (`ple_store`, `offload`)

This area file pins the numerical and determinism guarantees for Apple Silicon NVMe SSD weight and
lookup-table offloading (`--offload`, `--ple`/`--shard`/`--engram`, `crates/rustymetal/src/ple_store/`,
and `crates/rustymetal/src/offload/`). It is linked from [FP_CONTRACT.md](FP_CONTRACT.md).

## 1. Scope & Execution Tier

Offloading is **placement-only**: it moves weight and table bytes between NVMe SSD files and bounded
host / unified-memory buffers without changing any floating-point operation, rounding boundary, or
reduction order.

- **Exact (`ExecMode::Exact`, Tier `T2`):** Rungs 1–3 (`StreamEngramOnly`, `HybridMoePool`,
  `SequentialLayerDoubleBuffer`) MUST match Rung 0 (`AllResident`) **0-ULP bit-for-bit** (`to_bits()`,
  `Device::Gpu == Device::Cpu == reference`) across `Dtype::F32`, `Dtype::F16`, and `Dtype::BF16`,
  single-token decode (`S = 1`), batched / MTP verification (`S > 1`), chunked and full prefill
  (`S >= 32`), edge shapes, canonical `NaN`, `+/-0.0`, `+/-Inf`, and subnormals.
- **Fast (`ExecMode::Fast`, Tier `T1`):** Remains deterministic per chip and OS (`T0`). Offload never
  implicitly changes execution tier. Autodiff and training continue to refuse `ExecMode::Fast`.

## 2. Parity Lemmas

1. **L1 (Byte Identity):** Streamed bytes equal resident bytes bit-for-bit. Block-quantised lookup
   rows are decoded via the exact `reference::gguf` block definitions (direct `Q8_0` 34-byte block
   `mul(f16_to_f32(d), q as i8 as f32)`, `NVFP4` with mandatory finite `F32 [1]` `.scale` folded
   into `planes.meta` via `reference::gguf::apply_nvfp4_scales` (`mul(kv, mul(ue4m3(d), sc))`), or
   `reference::gguf::repack` + `reference::gguf::dequant_f32` across all 26 `GgufFormat` variants),
   float rows widen via `reference::fp::canon` (`F32`), `f16_to_f32` (`F16`), `bf16_to_f32` (`BF16`),
   or `f8_e4m3_to_f32` (`F8_E4M3`) so non-canonical `NaN` payloads canonicalise identically to
   `0x7fc0_0000` on both Rung 0 and Rung 1, optional non-`NVFP4` scalar `.scale` multiplies in `f32`
   via `reference::ops::mul`, and final storage rounds once into the active model `dt` via
   `reference::dtype::Dtype::store` (or canonicalised `f32` under `Dtype::F32`). No re-quantisation
   or rescaling occurs.
2. **L2 (Operation Order):** Host row gather emits an ordinary `[B, T, total_out_cols]` `Array` leaf
   in `dt`, leaving downstream projections, norms, gated combinations, and causal convolutions
   identical to Rung 0 ([FP_CONTRACT_QWEN4.md](FP_CONTRACT_QWEN4.md) §4).
3. **L3 (Schedule & Cache Independence):**
   - `PleRowCache2Q` stores decoded rows in the active model `dt` (`F32`, `F16`, or `BF16` via
     `reference::dtype::Dtype::store` — never hardcoded `BF16`), so a 2Q cache hit produces the exact
     same bits as a cold NVMe `pread` miss, and cache capacity (`0` bytes vs `128 MiB`) never changes
     output bits.
   - `PlePrefetchPool` deduplicates and sorts cold misses in `BTreeMap<(u16, u64), MissJob>` LBA order
     and inserts decoded rows into `PleRowCache2Q` in deterministic sorted `(table_id, row_idx)` order
     only after all worker reads succeed (`UnexpectedEof` or worker panic mutates zero cache entries).

## 3. PLE & Multi-Head Hashed N-Gram (`Engram`) Addressing (`T0` Host Exact)

- **Context Cursor (`EngramContextCursor`):** `36`-byte `Copy` ring/shift state (`[u32; 8]` + `u32`
  length) supporting $O(1)$ snapshot/restore on MTP draft token rejection and 0-ULP equivalence
  between arbitrary chunked prefill and full-sequence evaluation.
- **Addressing Schemes (`AddressingScheme`):**
  - `Direct1Gram { table_id, vocab_size }`: `tok < vocab_size` selects `Some(tok)`; `tok >= vocab_size`
    (1-gram OOV) returns `None` and fills `+0.0` in `dt` (never clamps).
  - `Qwen4Native(PleConfig)`: delegates directly to `reference::qwen4::ple_ngram_rows`
    ([FP_CONTRACT_QWEN4.md](FP_CONTRACT_QWEN4.md) §4.1); any row `>= table_rows` fails closed.
  - `HashedNgram`: maps raw token IDs through precomputed `engram.vocab_map` (`u32[vocab]`, where
    `u32::MAX` denotes OOV -> `None` -> `+0.0` fill; missing `engram.vocab_map` is refused fail-closed
    without guessing Unicode/NFKC normalisation; raw token `>= vocab_map.len()` fails closed). Validates
    odd 64-bit multipliers (`m & 1 == 1`) and pairwise-disjoint prime head ranges (`<= i32::MAX`)
    within `table_rows` upfront. At sequence position `pos` (`0`-based across `prev` + `tokens`, with
    `prev = []` when `batch_size > 1`), context slots are `ctx[0] = map(tok[pos])` and for
    `s in 1..ngram_size`, `ctx[s] = map(tok[pos - s])` when `pos >= s`, else the BOS sentinel
    `Some(compressed_vocab_size as u64)`. For each width `n in 2..=ngram_size`:
    - If any `ctx[0..n]` is `None` (OOV), all `heads_per_ngram` heads for width `n` resolve to `None`
      (`+0.0` fill).
    - Otherwise, `mixed = (0..n).fold(0u64, |acc, j| acc ^ ctx[j].wrapping_mul(multipliers[j]))`, and
      for `g in 0..heads_per_ngram` (`h = (n - 2) * heads_per_ngram + g`), head `h` resolves to
      `Some((mixed % head_vocab_sizes[h]) + head_offsets[h])` (refused if `>= table_rows`).
    Any referenced `table_id` missing from `table_row_limits` fails closed with
    `UnknownTable { table_id }`.

## 4. `F8_E4M3` Lookup Decode (`GgmlType::F8_E4M3`, `ggml_type = 43`)

- **Bit-level widening (`reference::fp::f8_e4m3_to_f32`):** OCP E4M3FN (`1` sign bit, `4`-bit exponent
  bias `7`, `3`-bit mantissa, no infinities):
  - `exp == 0, man == 0`: signed zero `(sign << 31)` (`+0.0` for `0x00`, `-0.0` for `0x80`).
  - `exp == 0, man in 1..=7`: exact subnormal `(-1)^sign * mul(man as f32, 2^-9)`.
  - `exp == 15, man == 7` (`0x7f`, `0xff`): canonical `NaN` (`0x7fc0_0000`).
  - Otherwise: exact normal `(sign << 31) | ((exp + 120) << 23) | (man << 20)` (range `+/-448.0` at
    `0x7e` / `0xfe`).
- **Scale tensor rule:** On `F8_E4M3` PLE/Engram lookup tables, an absent `*.scale` defaults to
  `1.0_f32`; if `*.scale` is present, it MUST be a finite `F32 [1]` scalar (malformed shape/type or
  non-finite `NaN`/`Inf` fails closed).

## 5. Pinned Diagnostic & Failure Strings (Slice 1)

- `F_NOCACHE` fallback (stderr, exit 0):
  `warning: offload: F_NOCACHE unavailable for {path} ({errno}); continuing with OS page cache`
- `--prefetch` note on streamed Rung 1+ tables (stderr, exit 0):
  `offload: --prefetch applies to resident mapped weights only (streamed tables use the bounded hot-row cache)`
- Parse-time CLI refusals (exit 2):
  - `--offload: expected auto, none, engram, moe or layer, got "{val}"`
  - `--mem-budget-mib: expected a positive integer, got "{val}"`
  - `--moe-cache-mib: expected an integer in 0..=65536, got "{val}"`
  - `--ple: expected a path, got ""` (same for `--shard`, `--engram`)
  - `--no-mmap cannot be combined with --offload {mode}` (`engram|moe|layer`)
  - `--cpu cannot be combined with --offload {mode}` (`engram|moe|layer`)
  - `--mem-budget-mib cannot be combined with --memory-budget; --memory-budget is the multi-model router budget (bytes)`
- Runtime errors (exit 1):
  - `offload: external shard {path}: truncated read at offset {off} (expected {n} bytes)`
  - `offload: ple prefetch worker panicked`
  - `offload: prefetch batch already in flight (batch_id={id})`
  - `offload: ple_store overflow (table={t}, row={r}, col_cursor={c}, seg_cols={s}, total_out_cols={tot})`
  - `offload: engram token {tok} out of vocabulary range {vocab}`
  - `offload: engram row {row} out of table range {rows}`
  - `offload: --offload engram requires a PLE or Engram table; this model has none`
  - `offload: --offload moe requires a MoE model; this model has no MoE layers`
  - `offload: --no-mmap forbids reading the shard during inference, but --offload auto planned {Rung}; pass --offload none`
  - `offload: --offload auto needs system memory limits (probe failed); pass --mem-budget-mib`
  - `offload: --moe-cache-mib requires MoE layers`
  - `--ple: {path}: {io error}`
  - `offload: --ple shard has no per_layer_token_embd.weight` / `--ple shard {path}: missing tensor "per_layer_token_embd.weight"`
  - `--ple shard {path}: per_layer_token_embd.scale F32 [1] given in both the model and the --ple shard`
  - `per_layer_token_embd.scale must be finite F32 [1], got {shape:?} {ty}`
  - `GGUF split {n}/{count} missing non-PLE tensors (expected {want}, found {got}, overridden_ple={ov})`
  - `engram: missing metadata key "{key}"`
  - `engram: missing compressed-vocab table "engram.vocab_map"; refusing to guess a Unicode normalisation`
  - `engram: "engram.vocab_map"[{tid}] = {v} >= compressed vocab size {vmax}`
