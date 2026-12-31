# Floating-Point Contract — SSD Offloading (`ple_store`, `offload`, `moe_store`)

This area file pins the numerical and determinism guarantees for Apple Silicon NVMe SSD weight and
lookup-table offloading (`--offload`, `--offload-embed`, `--mem-budget` / `--mem-budget-mib`, `--moe-cache-mib`, `--pin-moe-layers`,
`--ple`/`--shard`/`--engram`, `crates/rustymetal/src/ple_store/`, `crates/rustymetal/src/ple_ring.rs`,
`crates/rustymetal/src/ple_overlay.rs`, `crates/rustymetal/src/offload/`,
`crates/rustymetal/src/moe_store/`, and `crates/rustymetal/src/gguf/{host_embed,open_plan,embedding}.rs`). It is linked from [FP_CONTRACT.md](FP_CONTRACT.md).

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

For WSP copy-on-read damping, a pending PLE step uses the overlay factors it saw at submission.
An apply or rollback preserves affected pending cache hits before invalidating them. If the overlay
version changes, that step’s fetched rows are excluded from cache insertion. See
[the WSP contract](FP_CONTRACT_WSP.md) §12.4. The covariance builder samples
the clone-shared `PleTable` overlay generation at entry and before writing the final
cache, which detects apply-and-restore cycles between the samples (§12.1).

### Host token embedding and bundled MTP

An untied GGUF can place `token_embd.weight` in host memory (`HostEmbedTable`, `gguf/host_embed.rs`,
carved out of Metal weight windows via `OpenBarrier::host_table`) while keeping its separate
`output.weight` projection resident (same 2-D shape, distinct `(shard, offset)`, non-empty
`output.weight`, supported decoder architecture, and `Dense(F32|F16|BF16)` or any of the 26
`GgufFormat` variants). Under GPU `OffloadMode::Auto`, the GGUF placement path checks
`should_auto_offload_embed` (`resident + reserve > cap`, `moe_store/gguf_load.rs:408-425`), sets
`GgufPlacement::offload_embed = true`, and subtracts `embed_bytes` from `fixed` before MoE planning
(passing `untied_embed_bytes = 0` to the generic footprint planner at `moe_store/gguf_load.rs:131-135`),
keeping `OffloadRung::AllResident` and `0` offloaded MoE layers when the reduced working set fits
before streaming MoE experts; the separate generic footprint planner (`offload/plan.rs:250-254`)
represents this as `OffloadPlan::HostEmbedTable`. In Exact mode this gather matches the resident
embedding bit for bit on CPU and Metal. Raw F32, F16 and BF16 copies preserve the stored bits,
including NaN payloads, signed zero, infinity and signed subnormals. With F32 residuals, F16/BF16
rows widen exactly, preserving zero and subnormal signs and producing the canonical F32 NaN as
specified by the [dtype contract](FP_CONTRACT.md). Quantized rows use the
[GGUF decoder](fp-contract/quant.md). For NVFP4, `.scale` must contain positive, finite `F32`
values (`gguf/embedding.rs:43-45`, `gguf/scale.rs:29-46`) with length `1` (scalar) or `rows`
(per-row), and the decoder rounds the product of the UE4M3 block scale and the selected source row's
F32 scale before multiplying by the decoded E2M1 value. Token order, repeated ids and output dtype
are independent of gather size and
worker count (`tokens.len() < 16` single-threaded; `>= 16` up to `min(available_parallelism, 16)`
workers). An empty gather has shape `[0, cols]`. An out-of-vocabulary id (`token >= rows`) or an
output element count exceeding `u32::MAX` returns `Error::InvalidArgument`.

When bundled MTP is disabled before open (`GgufLoadOptions::skip_mtp = true`), its tensor ranges
(`mtp.*`, `nextn.*`, and `blk.{physical_layers..block_count}.*`) are excluded from device weight
windows (`OpenBarrier::skip`) and `--prefetch`. Each shard's cross-platform `FileStamp` is verified
before and after header validation (`GgufHeaderPlan::read`) and again when opening weight windows
(`GgufHeaderPlan::open`). The decoder trunk uses the same weights and arithmetic as a resident load
with the bundled head disabled. Host-offloaded token embeddings are refused fail-closed by full
fine-tuning ([FP_CONTRACT_FULL_FINETUNE.md](FP_CONTRACT_FULL_FINETUNE.md)), LoRA dense merge
([FP_CONTRACT_LORA_MERGE.md](FP_CONTRACT_LORA_MERGE.md)), LoRA in-memory base-model identity
([FP_CONTRACT_LORA_RESUME.md](FP_CONTRACT_LORA_RESUME.md)), and WSP editing
([FP_CONTRACT_WSP.md](FP_CONTRACT_WSP.md) §8).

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
   - `ShardedRowCache` (64-shard, 16-way set-associative W-TinyLFU with 1 Window way, 15 Main SLRU
     ways with up to 12 Protected ways, 4-row 4-bit saturating Count-Min Sketch, and Doorkeeper)
     and legacy `PleRowCache2Q` store decoded rows in the active model `dt` (`F32`, `F16`, or `BF16`
     via `reference::dtype::Dtype::store` — never hardcoded `BF16`), so a cache hit produces the
     exact same bits as a cold NVMe scatter read miss, and cache capacity (`0` bytes vs `128 MiB`)
     never changes output bits. `ShardedRowCache::with_budget_bytes(0, dt)` (or any budget below
     `ShardedRowCache::min_active_budget_bytes()`) allocates `0 B` on the heap (`shards: Vec::new()`);
     positive active budgets charge headers, sketch/Doorkeeper, narrow `256 B` slab cells, and
     budgeted `RowWords` overflow strictly within `budget_bytes`.
   - `StreamedPleStore` drives `ScatterPrefetchPool` (`1` I/O producer + `1` decode consumer; legacy
     `PlePrefetchPool` remains in `prefetch.rs` for the `RandomAccessBlob` compatibility path), which
     deduplicates step misses via reusable zero-steady-state-allocation `DedupeArena` (keyed by
     `(table_id, row_idx)` with `u32` epoch rollover), resolves checked physical shard spans through
     `TableLayout` (`ShardMap` + `8 KiB` `build_coalesced_4k_reads` within a single shard, with
     multi-page fragment fallback for rows wider than `8 KiB` or with aligned spans `> 8 KiB`),
     drives `metal::sys::scatter::ScatterReadBackend` (resolving leaf shard symlinks before
     `O_NOFOLLOW`, with Darwin 3-mode `Disabled | Preferred | Required` cache policy preserving
     failing shard path, op `F_NOCACHE`/`F_RDAHEAD`, and OS errno), pipelines waves (at most 64
     aligned reads per backend `read_scatter` call, chunking waves for wider rows whose aligned
     fragments exceed 64 in a single `PlannedWave`) across two `HostVecRingChannel` slots, and
     stages a `StagedCacheCommit` that replays hit recency in first-occurrence order, records miss
     counts, and admits decoded misses in deterministic sorted `RowKey = (table_id, row_idx)` order
     only after all reads, decodes, and gathered-row `Array` publication succeed and
     `overlay_version` matches the step snapshot. For a fixed-dtype step with matching
     `overlay_version`, failures during read, decode, or gathered-row `Array` publication (or
     worker panics) mutate zero cache entries, recency, or sketch counters; however, a dtype switch
     replaces `ShardedRowCache` at `submit_step` before fallible submission, WSP overlay edits
     independently invalidate touched rows, and in `finish_with_metal_consumer` the staged cache
     update commits immediately after gathered-row `Array` publication—before downstream consumer
     build, `eval_submit`, or `wait` errors occur.
   - Output publication via `TableRingChannel`: ordinary lazy `PleStepTicket::finish` emits owned
     `Array` storage, while scoped `PleStepTicket::finish_with_metal_consumer` publishes into a
     2-slot `Unpooled` `StorageModeShared` `MetalUmaTableChannel` on `Device::Gpu` gated by matching
     consuming `EvalTicket::wait()` retirement plus `Arc::get_mut` exclusivity (falling back to owned
     storage on CPU, when both slots are unavailable/aliased/poisoned, or when payload exceeds slot
     capacity; poisoning a slot on `from_unpooled_ring_storage`/`eval_submit`/`wait` failure and
     leaving abandoned unretired slots permanently `AwaitingFence`). Reused slots explicitly
     overwrite every skipped (`Option<u64>::None` / `InactiveBatchPad` / exact `0.0` WSP damp) span
     with canonical `+0.0` in the active `dt` (`write_canonical_zero_span`, clearing any prior `-0.0`
     or non-zero bytes).

## 3. PLE & Multi-Head Hashed N-Gram (`Engram`) Addressing (`T0` Host Exact)

GGUF offload requires the baked `engram.vocab_map` for `HashedNgram`. The
DeepSeek-V4.1 GGUF loader separately requires `deepseek41.engram.token_map`.
Derivation from `tokenizer.json` is reserved for the DeepSeek-V4.1 Safetensors
contract, with vocabulary sizes and a live pad ID checked before opening Engram
tables. See [the DeepSeek-V4.1 token-map contract](FP_CONTRACT_DEEPSEEK41.md#hyper-connections-and-engram).

- **Context Cursor (`EngramContextCursor`):** `36`-byte `Copy` ring/shift state (`[u32; 8]` + `u32`
  length) supporting $O(1)$ snapshot/restore on MTP/DSpark draft token rejection and 0-ULP equivalence
  between arbitrary chunked prefill and full-sequence evaluation. Unified `NgramIndexPlan`
  (`Qwen4PlePlan`, `DeepSeekEngramPlan` / `AddressingScheme::DeepSeek41Engram`) separates read-only
  `plan_step` (producing validated `Option<u64>` row requests across all configured layers from the
  same pre-step history snapshot and staging cursor transitions, with `InactiveBatchPad` emitted as
  `None` and never mutating history) from atomic `commit_step` (published once at the batch success
  boundary). For explicit DeepSeek checkpoints with `ngram_size > 9`, full `ngram - 1` history is
  preserved without silent truncation.
- **Addressing Schemes (`AddressingScheme`):**
  - `Direct1Gram { table_id, vocab_size }`: `tok < vocab_size` selects `Some(tok)`; `tok >= vocab_size`
    (1-gram OOV) returns `None` and fills `+0.0` in `dt` (never clamps).
  - `Qwen4Native(PleConfig)`: delegates directly to `reference::qwen4::ple_ngram_rows`
    ([FP_CONTRACT_QWEN4.md](FP_CONTRACT_QWEN4.md) §4.1); any row `>= table_rows` fails closed.
  - `DeepSeek41Engram(DeepSeekEngramPlan)`: preserves signed `token_map` dead-token (`< 0` ->
    `TokenStepKind::DeadBarrier`) monotonic `compressed_pad` lag-latching matching
    [FP_CONTRACT_DEEPSEEK41.md](FP_CONTRACT_DEEPSEEK41.md#hyper-connections-and-engram), hashing
    into real table rows (never substituting `+0.0` unless an explicit zero-gate `engram_mask` is
    active).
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
- **Block `MXFP8` (`UE8M0` + `E4M3FN`) reference boundary (`reference::mxfp8::decode_mxfp8_block32`):**
  `decode_ue8m0(0xff)` MUST fail closed with `Err("UE8M0 NaN scale 0xff")`; reserved `E4M3FN`
  weight bytes `0x7f`/`0xff` fail closed with `Err("E4M3FN NaN weight byte")` in block decode (and
  widen to canonical `0x7fc0_0000` NaN in scalar `f8_e4m3_to_f32`); exponent bytes `0` (`2^-127`
  IEEE subnormal) and `1` (`2^-126`) widen through `f64` before narrowing to `f32` (DAZ-safe).

## 5. Pinned Diagnostic & Failure Strings (Slice 1)

- `F_NOCACHE` fallback (stderr, exit 0):
  `warning: offload: F_NOCACHE unavailable for {path} ({errno}); continuing with OS page cache`
- `--prefetch` note on streamed Rung 1+ tables (stderr, exit 0):
  `offload: --prefetch applies to resident mapped weights only (streamed tables use the bounded hot-row cache)`
The offload parser accepts `--mem-budget BYTES` as a working-set override.
Its byte parser accepts unsigned integers and binary `K`, `M`, `G`, and `T`
suffixes in either case. A value of at least 1 MiB is required and the planner
receives whole MiB, computed as `bytes >> 20`. `--mem-budget-mib N` takes positive
integer MiB directly.

- Parse-time CLI refusals (exit 2):
  - `--offload: expected auto, none, engram, moe or layer, got "{val}"`
  - `--mem-budget: expected a byte size >= 1M (e.g. 512M, 48G), got "{val}"`
  - `--mem-budget-mib: expected a positive integer, got "{val}"`
  - `--moe-cache-mib: expected an integer in 0..=65536, got "{val}"`
  - `--ple: expected a path, got ""` (same for `--shard`, `--engram`)
  - `--no-mmap cannot be combined with --offload {mode}` (`engram|moe|layer`)
  - `--cpu cannot be combined with --offload {mode}` (`engram|moe|layer`)
  - `--offload-embed cannot be combined with --cpu` / `--no-mmap` / `--offload none` / `--fuse-adapter`
  - `--mem-budget / --mem-budget-mib cannot be combined with --memory-budget; --memory-budget is the multi-model router budget (bytes)`
- Pre-load / header-time `--offload-embed` refusals (exit 2; `gguf/open_plan.rs:180-182,243-264`, `examples/serve/args.rs:292-304`, `examples/generate/startup.rs:77-94`):
  - `--offload-embed requires a GGUF decoder model`
  - `--offload-embed requires untied GGUF embeddings (separate output.weight)`
  - `--offload-embed is unavailable for this model or embedding type`
- Runtime errors (exit 1):
  - `{path}: GGUF changed during header validation` / `{path}: GGUF changed after header validation`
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

## 6. MoE Hot-Expert Slot Pool & Sequential Layer Double-Buffer (Slice 2, `moe_store`)

### 6.1 Byte Identity & 3-Way Layout Classification (`OffloadWeightFormat`)
Offloaded MoE expert weights reuse `OffloadWeightFormat { Dense(Dtype), Gguf(GgufFormat) }` across all
26 `GgufFormat` variants (`Q8_0`, `Q4_K`, `Q6_K`, `Q5_K`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`,
`Q3_K`, `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, `IQ4_XS`,
`MXFP4`, `NVFP4`, `TQ1_0`, `TQ2_0`, `Q1_0`, `Q2_0`, `PTQ1_0`) and dense floats (`F32`, `F16`,
`BF16`), with **zero new MSL shaders** and **zero new `Prim`**. Every slot arena stores dense
row-major planes `[pool_slots, N, qs_per_row]` (and `[pool_slots, N, meta_per_row]` when
`!interleaved()`) at base offset `0` (`HostMem::zeroed`, `16 KiB` page-aligned, `Unpooled`, exact
whole-row expert stride `w_es = N`; NO `16 KiB` per-slot stride padding):

1. **Verbatim single-plane** (`Dense(F32|F16|BF16)` | `Gguf(Q4_0|Q8_0|Q2K|Q3K|Q4K|Q5K|Q6K|Q1_0)`): `arena_qs == raw && arena_meta == 0`;
   direct `read_exact_at` verbatim bytes into slot.
2. **Repacked interleaved single-plane** (reserved for future non-verbatim single-plane formats): `arena_qs > 0 && arena_meta == 0`;
   `read_exact_at` + `reference::gguf::repack_into_slices` with empty `meta` (`None`).
3. **Repacked split-plane `(qs, meta)`** (all remaining `GgufFormat` variants): `arena_qs > 0 && arena_meta > 0`;
   `read_exact_at` + `reference::gguf::repack_into_slices` (folding `NVFP4` `.scale` into `meta` via
   `reference::gguf::apply_nvfp4_scales`).

A Q4_0 expert occupies `N * (K / 32) * 18` bytes in its raw 16-bit QS arena.
For Q5_K, an expert with `N` rows of width `K` occupies `N * (K / 256) * 176`
bytes in the `U32` QS arena. Its blocks retain the original GGUF byte order.
The [offload layout test](../crates/rustymetal/tests/offload/moe_store_slice2.rs)
checks Q5_K in the verbatim class.

Slot arenas are keyed **per component** via `ComponentPoolKey { format: OffloadWeightFormat, rows, cols }`
so mixed dynamic quants (e.g. `UD-IQ1_M`, `Q4_K_M`, WSP `--tensor-type`) share pools without
whole-layer tuple fragmentation. Fused `ffn_gate_up_exps` uses 2-arena `FusedGateUpDown` on
`Inkling2` always, and on `Gemma 4`/`DeepSeek2`-family (`Mistral 4`) only when dense or (`interleaved()` and
`(I * qs_per_row(K) * qs_dtype().size()) % 4 == 0`); planar formats and unaligned 2-byte-carrier (`Q4_0` / `Q8_0` / `Q3_K` / `Q6_K` / `Q1_0`) `I` (odd `I` × odd blocks per row) use 3-arena
`(gate, up, down)` via one `2*I` read split into `0..I -> gate` and `I..2*I -> up`.
`MoeArchKind::NemoChonk` scans trunk 2-matrix (`up`/`down`, `UpDownOnly`) Shortcut-MoE blocks
(`moe_store/gguf_scan.rs`), keeping any inline `blk.{layers}` MTP block resident and refusing
`ffn_gate_exps.weight` fail-closed.

### 6.2 `MoeSlotDirectory` Determinism & Two-Phase Atomic Rollback
- Each slot holds `(key: Option<ExpertKey>, tier: Free|Probation|Protected, last_touch_tick: u64, pinned_step: u64)`.
- `step_id` starts at `1`, advances monotonically, and skips `0` on `u64::MAX` wrap.
- `tick` is strictly monotone; on `u64::MAX` wrap, all occupied slots are renumbered `1..=k` preserving
  `(tier_rank, last_touch_tick, slot_id)` order before incrementing.
- `reserve_layer_batch` sorts and deduplicates a copy of `active_experts` for its capacity check.
  If `unique > capacity` it returns `PoolExhaustedByActiveStep { requested_unique, capacity }`
  before any mutation. Both resolution passes use the original request order. Repeated misses
  reuse the first reserved slot for that key in the batch.
- **Two-pass resolution:** Pass 1 pins and promotes all warm hits (`pinned_step = cur_step`, tick
  bump, `Probation -> Protected` only if `pinned_step != cur_step` with `protected_cap = 3 * n / 4`
  and over-cap demotion preferring unpinned oldest `Protected` while keeping `pinned_step`) BEFORE
  Pass 2 selects victims for misses (`Free` lowest `slot_id` -> oldest unpinned `Probation` -> oldest
  unpinned `Protected`, ties broken by lowest `slot_id`).
- **Two-phase I/O commit/rollback:** Miss slots are reserved outside `index` until LBA-sorted parallel
  `pread` + repack and safe `Arc::get_mut` + `Storage::write` succeed; `commit_loaded_slots` inserts
  them in `Probation`, while any `IoFailure` / `RepackFailure` / `ArenaInUse` calls `rollback_misses`,
  reverting victim slots to `Free` and removing them from `index` (zero stale/half-written hits).
- **Slot ownership.** Seeding and commit install one `Probation` slot per `(layer, expert)` key.
  Installing a key clears any occupant of the destination slot. If that key was indexed at a
  different slot, the new slot takes ownership and the old slot becomes `Free`. Eviction and
  rollback remove a lookup only if the cleared slot still owns it. Clearing a `Protected` slot
  decrements `protected_count`.
- **Prefill seeding order.** `seed_prefill_banks` clears the directory, then seeds Bank 0 followed
  by Bank 1, each in ascending expert order. It skips a bank if `num_experts > u16::MAX` or the
  half-open slot range `[base, base + num_experts)` overflows or exceeds capacity. Seeded slots
  use `pinned_step = 0`. When both banks reach the directory with the same key or slot, the later
  placement takes ownership.

### 6.3 Operation Order, Side-Tensor `orig_idx`, Chunking & Prefill Double-Buffering
- **Slot remap & OOR guard:** `slot_id` remapping touches ONLY the gathered base-weight index. Routing,
  `RouteWeights`, shared experts, combine (ascending expert ID `j in 0..k` FMA chain from `+0`,
  `R_dt` once), `gemma4` `down_exps_scale`, `lora/ffn.rs` (`adapt_gathered_all`, `scale_input_gathered`),
  and unfused `gpt_oss` bias (`gather_gguf_matmul(&slot_ids)` + `add_expert_bias(&orig_idx)`) use
  `orig_idx`. Any `expert_id >= E` maps to `u32::MAX` with zero SSD I/O, preserving canonical `NaN`.
- **Power-of-2 micro-batch chunking (`partition_tokens_by_slot_cap`):** Enforces `pool_slots >= top_k`
  and `>= 1` token/chunk; non-final chunks are clamped to powers of 2 so `PLAN_CACHE` (`PLAN_CACHE_MAX = 256`)
  sees `<= 2` extra keys/layer with 0-ULP parity to unchunked evaluation.
- **Prefill (`S >= 32`) & Rung 3 (`SequentialLayerDoubleBuffer`):** Single global recycled staging
  pool sized to `max_layer_arena_bytes`:
  - *Opt A (`pool_budget >= 2 * max_layer_arena_bytes`):* two global `Unpooled` `Arc<Storage>` banks
    (`Bank 0`/`Bank 1`, offset `0`, 256B-aligned component planes), overlapped via `eval_submit()` +
    `EvalTicket::wait()` (`Arc::get_mut` exclusivity, zero new `unsafe`).
  - *Opt B (`pool_budget < 2 * max_layer_arena_bytes`):* single global `Unpooled` GPU bank + one
    global recycled host bounce `Vec<u8>` (`PrefetchShared`), copied post-`EvalTicket::wait()`.
  - Multi-turn `Decode -> Prefill` awaits pending decode GPU fence and clears `MoeSlotDirectory`;
    `Prefill -> Decode` awaits `ticket_last`, restores decode arenas, and seeds only completed banks
    (`E <= u16::MAX`); mid-prefill `IoFailure` clears `bank_loaded_layer`, clears `MoeSlotDirectory`,
    awaits live `EvalTicket`s, and RAII-joins workers.
- **NemoChonk pre-mixer `pread` overlap & budget accounting (`gguf/model.rs`, `moe_store/{gguf_load,eval_node,decode_exec,dispatch_arch}.rs`, `nemochonk/forward.rs`):**
  - Before sizing `MoeOffloadStore`, NemoChonk supplies `arch_kv_override` (true `kv_est.peak_bytes`
    including FP32 DSA `idx_k`, tiled `QsaSelect` scratch, and GDP-3 state, plus `spec_steps_bytes`
    via `ModelMemoryFootprint::with_extra_scratch`) and deducts resident trunk + inline MTP
    (`fixed_backbone_bytes`), `kv_est.peak_bytes`, `engram_bytes`, `spec_steps_bytes`, and the
    Rung 2 `prefill_staging_reserve` (`max_layer_bytes`) using checked `mib_to_bytes`.
  - Under `OffloadRung::HybridMoePool` with `should_overlap_decode(rows)` (`0 < rows < 32`),
    `nemochonk::forward` routes the pre-mixer `shortcut` tensor (`NemoChonkMoe::prepare_routed`),
    submits the mixer command buffer via stack-owned `eval_submit` (zero MoE arena handles bound),
    stages decode experts on CPU via `stage_decode_layer_overlap` (enforcing `Arc::get_mut`
    exclusivity and `ShortPread` detection), awaits `mixer_ticket.wait()?`, and consumes the
    `PreparedDecodeSpan` through `NemoChonkMoe::finish_routed` -> `dispatch_arch::eval_prepared_span`
    at `0-ULP` Exact parity with resident NemoChonk ([FP_CONTRACT_NEMOCHONK.md](FP_CONTRACT_NEMOCHONK.md) §8).
- **Shared metadata-only MoE offload planner (`gguf/open_plan.rs`, `moe_store/{layout,partition,gguf_scan,gguf_load}.rs`, `gguf/model.rs`, `serve/{admission,loader/admission}.rs`):**
  `plan_gguf_moe_offload_meta` operates on pure `MoeLayerMetaDesc` descriptors via `partition_meta_layers[_forced]`,
  and `GgufHeaderPlan::placement_with_mtp_for_facts` / `Gguf::open_planned` / `Gguf::load_planned_model`
  bind the planned placement (`offload_embed`, `skip_mtp`, `kv_reserve_bytes`, `budget_override_bytes`,
  and `PlannedMoeOffload`) directly from pre-open header admission into weight mapping and loading.
  When `budget_override_bytes` is `Some(cap)`, `cap` drives both `PreflightMemoryLimits`
  (`metal_working_set_budget_bytes = cap`, `safety_margin_bytes = 0`) and the post-backbone `remaining` budget
  (`moe_store/gguf_load.rs:90-256`). Callers that pass an admitted `GgufPlacement` directly into
  `Gguf::open_planned` and `Gguf::load_planned_model` (standalone `serve` at `examples/serve/args.rs:340,361-368`,
  and router `prepare_model_admission_with_header` / `for_budget` without `estimated_bytes_override` at
  `serve/loader.rs:443-454`, `gguf/open_plan.rs:499-510`) reuse that exact admitted rung, resident layer
  set, pool sizes, and OptA/OptB prefill staging mode at load. In the router, the optional admission
  cap is the minimum over available limits of `mem_budget` and `shared_limit.saturating_sub(used)`
  (where `shared_limit` is the minimum of available `router_budget` and `host_usable`), and GGUF
  placement receives the lower override `cap.saturating_sub(ancillary_weight_bytes)` after deducting
  external draft, sidecar, external MTP model, and vision projector weights, alongside the admitted
  KV reservation (including NemoChonk's `kv_bytes_skip_mtp` runtime reserve when retrying with
  bundled MTP disabled; `serve/loader/admission.rs:189-199,219-226,251-259,312-323,358-369`). For
  standalone paged Llama 4, `precheck_llama4_paged` plans separately with the full embedding in the
  inventory spine (`serve/admission.rs:299-339`) and forwards `PagedLoadReserve { kv_bytes, budget_bytes }`
  to `prepare_single_gguf` (`serve/admission.rs:437-460`, `examples/serve/args.rs:335-340`), where later
  GGUF placement can subtract the embedding for explicit or automatic host offload
  (`moe_store/gguf_load.rs:408-425`); its precheck and load-time placement match only when all planner
  inputs match, including the effective backbone.
- **Auto-MTP gating:** When MTP depth is unspecified (`default_mtp == true`) and an available,
  still-enabled bundled MTP head is present (`!load.skip_mtp && has_bundled_mtp()`, `gguf/open_plan.rs:589-606`),
  forced `OffloadMode::Moe | Layer` latches `skip_mtp = true` before opening weight windows, and
  `OffloadMode::Auto` retries placement with `skip_mtp = true` (and `kv_bytes_skip_mtp` when present)
  whenever initial placement lands on Rung 2/3 (`HybridMoePool` / `SequentialLayerDoubleBuffer`) or hits
  a partition/double-buffer budget failure. On any successful retry, `OffloadMode::Auto` returns that
  disabled placement and the `skip_mtp = true` fence persists (excluding bundled MTP tensor ranges from
  Metal weight windows and prefetch) even if the reduced footprint then fits Rung 0 or Rung 1
  (`gguf/open_plan.rs:589-606`, `offload/plan.rs:220-248`, `examples/serve/args.rs:335-345`). Model
  default MTP depth is retained only when initial placement admits Rung 0 or Rung 1 with bundled MTP
  otherwise enabled. Explicit `--mtp K` overrides bypass the SSD latch (`default_mtp == false`), subject
  to pre-open workflow checks that disable inline MTP (`serve/profile.rs:93-107`).
- **Training & WSP guards:** Reverse-mode autodiff (`vjp`/`value_and_grad`) refuses Rung 2–3 MoE offload
  fail-closed. For the same checkpoint, tokens, and probe selection, supported WSP probes use
  the Exact schedule and match Rung 0 bit-for-bit (0 ULP) on each supported rung through Rung 3.
  Nemotron-H refuses pre-down probes if a requested MoE layer has offloaded up or down experts.
  LFM2 refuses the probe if its gate, up, or down experts are offloaded.
  Routed weight edits require eligible resident float weights on LFM2 and are
  refused on Nemotron-H. The generic WSP edit guard refuses unpinned offloaded
  expert layers. See the [WSP probe contract](FP_CONTRACT_WSP.md#51-nemotron-h-and-lfm2-exact-probes-and-residual-taps).

### 6.4 Pinned Diagnostic & Failure Strings (Slice 2)
- `RX_STATS=1` plan telemetry line (stderr):
  `offload: plan {Rung} budget_mib {b} resident_moe_layers {r}/{m} moe_cache_mib {c} engram_cache_mib {e}`
- Planner / directory / arena / guard errors:
  - `offload: invalid expert geometry (moe_layers={m}, bytes_per_expert={b}, top_k_per_token={k})`
  - `offload: invalid layer geometry (max_layer_bytes={b})`
  - `offload: slot stride overflow (bytes_per_expert={b})`
  - `offload: pool exhausted by active step (requested_unique={d}, capacity={p})`
  - `offload: insufficient memory budget for {plan}`
  - `offload: slot arena referenced by live Array or in-flight GPU batch (strong_count={strong_count}); moe_arena: attempted CPU write while {n} GPU command buffers hold this arena` (`n = strong_count.saturating_sub(1)`)
  - `moe_store: short pread at offset {offset}: expected {expected} B, got {got} B ({detail})`
  - `moe_arena: required active slots ({need}) exceed MAX_EXPERTS (4096)`
  - `offload: training/backward unsupported on Rung 2/3 MoE offload; use --offload none|engram`
  - `offload: WSP unsupported on unpinned offloaded layer {layer}; pin via --pin-moe-layers {layer} or use --offload none|engram`
  - `offload: unknown pinned MoE layer {layer} (valid: {valid:?})`
  - `offload: cannot stream {name:?}: {fmt} is not readable verbatim or by single-expert repack`
  - `offload: {name:?} slot offset {byte_offset} is not 4-byte aligned`

### 6.5 Virtual MoE Extent Segments (`VirtualExpertSegment`)

Sealed `.extent.gguf` sidecars mounted via `--extent` / `--extent-dir` onto Rung 2 (`HybridMoePool`)
or Rung 3 (`SequentialLayerDoubleBuffer`) offloaded MoE layers (`extent/mount.rs`, `extent/mount_io.rs`,
`moe_store/{layout,decode_exec,eval_node,format_ops,loader,prefill_worker}.rs`) extend each touched
component's virtual expert ID space without copying weights into resident RAM:

- **Segment addressing (`ComponentSource::resolve_expert`, `moe_store/layout.rs`):** Each appended
  segment stores `VirtualExpertSegment { expert_start, expert_count, source_id, tensor_data_offset,
  expert_file_stride_bytes, expert_inner_offset_bytes, spec, raw_dense_dtype, blob }`, backed by an
  `O_NOFOLLOW | O_CLOEXEC` `PreadFile::from_open_file` (`F_NOCACHE` enabled) handle. Virtual expert
  IDs resolve in `O(1)` for Core (`e < e_core`) and `O(log M)` binary search over appended extent
  segments (`e >= e_core`), returning `(blob, source_id, file_offset, local_expert, spec, raw_dense_dtype)`
  for both decode miss loads (`decode_exec.rs`, `loader.rs`) and prefill worker staging
  (`prefill_worker.rs`).
- **Per-expert split `gate_up` coalescing (`format_ops::is_coalesced_split_gate_up_resolved`):**
  Coalesced single-`pread` `(gate, up)` loading is checked per resolved expert `(g, u)` so Core
  experts and appended extent segments may independently use fused `ffn_gate_up_exps` or split
  `ffn_gate_exps` / `ffn_up_exps` layouts within the same offloaded layer.
- **2-phase atomic registration & refusals:** All offloaded extent batches are pre-validated for
  arena compatibility (`ComponentSpec::arena_compatible`), `MAX_EXPERTS (4096)` / `u16::MAX` caps,
  and aligned byte extents via `MoeOffloadStore::validate_layer_extents_batches` in Phase 1 before
  Phase 2 calls `append_layer_extents_batches` and updates `OffloadedExpert.num_experts`.
  Mounting live `.extent.open/` staging onto any offloaded MoE layer is refused fail-closed upfront:
  `extent: REFUSED: --mount-staging is unsupported on Rung 2/3 offloaded MoE layers`.
- **Cold-extent prefetch elision during `extent step` (`moe_store/{eval_node,prefill_ring,prefill_worker,prefill_bank}.rs`):**
  When `MoeOffloadStore::set_exclude_extent_prefetch(true)` is active, `PrefillStagingRing` omits
  mounted sealed `extent_segments` from proactive background/sync layer loading (`segment_ranges`
  loads Core `0..core_end` only). Before binding Metal buffers, `prefill_bank.rs` checks routed
  `orig_idx` against each `extent_segment`: if zero tokens hit any sealed segment, `view_num_experts`
  clamps to `core_limit` (issuing `0` `pread` bytes on sealed extent FDs); if any token hits a
  cold sealed segment, a warning is logged on stderr and `reload_bank_with_extents` demand-loads
  the layer's full `[Core | extent_segments]` before dispatch.

## 7. Speculative Cross-Layer MoE Router Lookahead (Slice 3, `moe_store/lookahead*`)

Speculative lookahead during decode (`S = 1..4`) is **strictly side-effect-free** with respect to
numerical output and `MoeSlotDirectory` state:

- **L3 Invariance (0-ULP & Identical 2Q State ON vs OFF):**
  - Enabling or disabling lookahead MUST produce **0-ULP bit-identical** (`to_bits()`) outputs on
    both CPU and GPU under `ExecMode::Exact` AND **identical `MoeSlotDirectory` state** (slot
    assignments, `Free`/`Probation`/`Protected` tiers, `last_touch_tick`, `pinned_step`, `tick`,
    `step_id`, and `protected_count`).
  - Speculative reads run on a dedicated background worker into a bounded host-only
    `LookaheadStagingPool` (`8–16 MiB` cap, zero Metal `HostMem`, zero `unsafe`). They NEVER mutate
    GPU `MTLStorageModeShared` arenas or `MoeSlotDirectory` prior to `eval(&[orig_idx, ...])`
    completion and `Arc::get_mut` exclusivity checks.
  - Background staging repacks `(qs, meta)` planes using the exact same `repack_expert_bytes_with_cast`
    and `load_split_gate_up_pair` functions as synchronous Slice 2 loading (covering verbatim,
    repacked single-plane, repacked split-plane, `NVFP4` scales, coalesced split `gate_up`, and
    dense-float casts matching `expected_dense_expert_dtype`).
  - `fulfill_true_misses` copies only confirmed post-`eval` true misses into already-reserved victim
    slots, immediately abandons incomplete false positives without blocking, and falls back
    seamlessly to synchronous Slice 2 loading if the worker panics (RAII `PanicGuard` + `Drop` join
    with `PoisonError::into_inner`).
- **T0 Host Predictor (`LookaheadRouterWeights::predict_candidates_t0`):**
  - Uses deterministic host `f64` arithmetic with `reference::ops::sqrt_f64` and
    `reference::rope::exp_f64` (zero `libm`), optional pre-folded Gemma 4 `router.scale / sqrt(d_model)`
    RMSNorm, optional `pre_gate_bias`, optional `post_gate_bias` (`exp_probs_b`), and group-limited
    top-`topk_group` routing.
  - Non-finite (`NaN`/`+/-Inf`) scores are filtered out **before** sorting and summing `top2` per
    group (`grp_scores`) and before final candidate selection, so `NaN` can never outrank finite
    scores under `f64::total_cmp`.
  - `LookaheadRouterWeights::validate()` rejects `num_experts > u16::MAX` fail-closed with:
    `moe_lookahead: num_experts ({n}) exceeds u16::MAX`.
  - The model attachment path adds a router to the predictor only for a rank-2,
    row-major dense float weight with at most `u16::MAX` experts. If no router
    qualifies, it returns without enabling lookahead. Expert offloading can still run.
    [Router attachment](../crates/rustymetal/src/moe_store/lookahead_attach.rs)
- **Schedule & Adaptive Throttling:**
  - `resolve_lookahead_target` walks the logical execution schedule up to `max_hop_distance = 2`,
    following the configured core range and pass count for `inkling2_loop` and `glm_loop`
    and skipping pinned resident layers and non-MoE blocks. The GGUF budget scan counts
    each `glm_loop` core layer once per configured loop cycle (clamped to `1..=255`
    for the visit counter) and counts layers outside the core once.
    [Schedule attachment](../crates/rustymetal/src/moe_store/lookahead_attach.rs) ·
    [GGUF scan](../crates/rustymetal/src/moe_store/gguf_scan.rs)
  - `TransitionAccuracyMeter` is a float-free `u16` 16-prediction shift register (`>= 10/16` boost,
    `>= 4/16` sustain, `< 4/16` throttle to `0` with periodic 1-expert recovery probe), keyed by
    **`logical_step_idx`** (NOT `phys_layer`) so looped MoE passes throttle independently while
    `MoeSlotDirectory` remains keyed by `phys_layer`.
