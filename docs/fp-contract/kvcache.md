# FP Contract: KV Cache Modes (`rustymetal::kvcache`)

Part of [FP_CONTRACT.md](../FP_CONTRACT.md).

## KV cache modes (`reference::kvcache` ↔ `kvcache.metal`; `rustymetal::kvcache`)

The KV cache has a default mode and opt-in modes. **Every opt-in mode that drops, quantises or narrows cached keys
is a different model** from the default: its logits are not the default model's logits, and nothing here promises
they are close. Each mode is defined below exactly, so its bits are GPU == CPU (T2) under that mode. Quality
against the default is measured and reported (docs/inference.md, docs/roadmap-history-capabilities.md "Long context (item 3)"), never assumed.
Flash attention over these modes is pinned separately, each combination its own definition (window
blocks over absolute positions; 8-bit only: flash over the dequantised rows, read packed): [FP_CONTRACT_FLASH_KV.md](../FP_CONTRACT_FLASH_KV.md).

Notation: a forward call appends T tokens at positions `offset .. offset + T`; query row i has position
`p = offset + i`. K and V rows are the post-RoPE keys and the values of one KV head, D = head_dim. R = store
then load in the activation dtype dt. Positions are u32: `offset + T ≤ 2^32 - 1`.

**Modes.**

| Mode | Visible keys of query p | Storage per (token, KV head) | Default? |
|---|---|---|---|
| full | `0 ..= p` | D values in the store dtype (below) | yes |
| window W, sinks S | `{j ≤ p : j < S} ∪ {j ≤ p : p - j < W}` | D values in the store dtype | no |
| quantised (bits, G) | as full or window | one packed row (below) | no |

`window` W ≥ 1; `sinks` S ≥ 0 (S > 0 needs a window). Quantisation combines with either. The store
dtype of unquantised and sealed-KV rows is dt, except under f32 dt, where it is **bf16 by default** (f32 opt-in for unquantised caches, refused for sealed KV;
[FP_CONTRACT_KV_DTYPE.md](../FP_CONTRACT_KV_DTYPE.md): rounded on write, widened exactly on read; an
explicit 16-bit store is refused with affine or legacy TQ4 quantisation).

Block-H64 Stage-1 TurboQuant (`KvQuant::Tq4`, `KvQuant::TqK8V4`) and sealed Block-H64 (`KvQuant::SealedTq4`, `KvQuant::TqK4V2`, `KvQuant::TqK3V2`) are not this affine packed-row mode.
`Prim::KvQuantize`, `Prim::KvDequantize`, and the affine `Prim::KvAttention` refuse all non-affine modes (`Tq4`, `TqK8V4`, `SealedTq4`, `TqK4V2`, `TqK3V2`) with
`Error::Unsupported` (`"... requires TQ4 SoA ops"`) and refuse unresolved `KvQuant::Auto` via `Quant::check`. `flash::kv_supported` accepts a full-cache
`Tq4` / `TqK8V4` and refuses a windowed one with `ERR_SWA_WINDOW_SHIFT`
(`"kv_tq4: sliding-window (--kv-window), per-layer SWA, and --context-shift are not supported in Slice 1"`).
The affine flash encoder in `flash.rs` `encode_with` still returns
`Error::Unsupported("flash attention over TQ4 KV cache is not wired in Slice 1")`. The working full-cache
flash schedule is `T2FlashPrefillDecoded` in [FP_CONTRACT_TQ4.md](../FP_CONTRACT_TQ4.md) §5 (its own T2
definition, not 0-ULP equal to `T2Exact`), while sealed planes dispatch directly through `tq4::sealed::attend` (`KvCache::attend` bypasses `flash::kv_supported` for `is_sealed()`). In the legacy v2 layout, `tq4` and `tq-k8v4` use boundary Q8 protection (Slice 3, [FP_CONTRACT_TQ4.md](../FP_CONTRACT_TQ4.md) §7): the first and last attention slots use `Q8` when `--kv-tq4-protect-boundaries` is on (default), draft/MTP caches strip TQ4 (`for_draft()`), and `DeepSeek2` / `GLM-5` MLA caches auto-bypass TQ4 with a `stderr` notice (`resolve_kv_config`).
See [legacy v2 boundary layouts](../FP_CONTRACT_TQ4.md#legacy-v2-boundary-layouts) for
the validation and replay rules for older protected states.

### Sealed Block-H64 global KV

Eligible architectures (`Standard`, `Qwen35Hybrid`, `MiniCpm5`, `Gemma4`, `MuseGlimmer`,
and `Inkling2` with at least one global attention slot, `sealed_head_dim in {64, 128, 256, 512}`,
no external `--kv-window` or uniform model sliding window, and a 16-bit KV store dtype;
`kvcache/tq4/load.rs` `supports_sealed`) support the three-region sealed format
(`KvQuant::{SealedTq4, TqK4V2, TqK3V2}`; unresolved `KvQuant::Auto` is refused by
`KvCache::for_model` until resolved once at load by `offload::cli::resolve_kv_at_load`).
Load-time quantisation and sparse-routing admission (`offload/cli/kv_load.rs`) derive a
structural [`KvModelTopology`](../../crates/rustymetal/src/kvcache/topology.rs) strictly from
loaded tensors and layer hyperparameters (`KvSpanKind::{RecurrentState, SlidingWindow, FullGlobal}`,
`KvPlaneCoupling::{IndependentKV, SharedKeQV, LatentMla}`, `has_trained_indexer`, and
`GlobalKvBudget`; zero model-family string matching, enforced by `crates/policy/tests/policy.rs::no_model_names_in_kv_policy`):
- Explicit 2-bit value presets (`tq-k4v2`, `tq-k3v2`) require `KvModelTopology::allows_v2b()`
  (`global_kv_layers > 0` and every `FullGlobal` layer has `IndependentKV`), failing closed
  otherwise (`"kv_quant: 2-bit value quantization (tq-k4v2/tq-k3v2) is unsupported when global layers share K=V planes"`,
  `"... on compressed MLA latent KV caches"`, or `"... requires global layers with independent K/V planes"`).
- `--kv-quant auto` resolves to `none` when `!supports_sealed`, `slots == 0`, `has_latent_mla()`,
  or `global_kv_layers == 0`. Otherwise, when `auto_kv_conservative()` holds
  (`!allows_v2b()`, `has_trained_indexer()`, or `is_narrow_bottleneck()` where
  `global_kv_layers > 0 && (global_kv_heads <= 12 || global_kv_dims <= 4_096)`), it calls
  `preflight::autotune::solve_auto_kv_conservative` (keeping dense `none` when lightweight, else
  `SealedTq4` if it fits, else dense `none` if dense fits, never auto-downgrading to 2-bit V);
  wide independent-K/V topologies without trained indexers call `solve_auto_kv` (`none` ->
  `tq-k4v2` -> `tq-k3v2`).
- For non-classic-MLA models, `--kv-sparse-top-k` additionally requires
  `topo.allows_unsupervised_sparse(top_k, sink_blocks, tail_blocks)` (`!has_trained_indexer() &&
  !has_latent_mla()` and at least one layer not bypassing sparse routing, where `RecurrentState`
  always bypasses, `FullGlobal` bypasses when `has_trained_indexer`, and `SlidingWindow(W)`
  bypasses when `W / 64 <= top_k + sinks + tail`), refusing with
  `"--kv-sparse-top-k requires a model supporting sealed KV"`. DeepSeek V4.1 CSA2 is classified as
  `LatentMla` and refuses `--kv-window` / `--kv-quant` / `--kv-sparse-top-k` upfront via
  `validate_csa2_kv_overrides`.
Only full attention layers use the sealed format. SWA rings retain their lossless 16-bit store.
The first 16 positions stay in the 16-bit sink plane (`SINK_ROWS = 16`). The middle region
consists of irrevocable 64-token blocks (`SEAL_ROWS = 64`). The 80-row 16-bit tail
(`TAIL_ROWS = 80`) holds the remaining rows, including up to `SEALED_VERIFY_MAX_ROWS = TAIL_ROWS - SEAL_ROWS = 16`
speculative rows (`ERR_SEALED_VERIFY`: `"sealed KV verification supports at most 16 rows"`).
`KvCache::max_sealed_verify_draft()` returns `Some(15)` on sealed caches (`None` when unsealed) so
speculative passes enforce `1 + draft_len <= 16` rows across `serve/batch_step.rs` (MTP and
draft-model/n-gram drafts) and `serve/spec.rs`. Verification never seals draft rows: RAII helpers on
`KvCache` (`kvcache/tq4/sealed.rs`: `enter_sealed_verify`, `exit_sealed_verify`, `with_sealed_verify` /
`SealedVerifyGuard`, and `try_with_sealed_verify_batch` / `SealedVerifyBatchGuard`) validate
`rows <= 16`, normalize any complete `>= 64`-row committed tail block before draft rows enter, arm
`in_spec_verify = true` only for sealed slots being verified, and unconditionally restore each cache's
prior `in_spec_verify` on return, error, or unwind. `try_with_sealed_verify_batch` checks
`caches.len() == verify_rows.len()` (`"sealed KV verify batch length mismatch ({}, {})"`), fast-paths
batches containing no sealed caches without arming any guard, pre-validates `rows <= 16` on all sealed
caches before mutating any state, and arms only slots with `verify_rows[i] > 0` (`serve/batch_step.rs`,
while single-slot non-sidecar `serve/spec_sidecar.rs::verify` wraps `model.forward` in
`with_sealed_verify`). Rejection reduces the visible tail length, and the next committed append seals
any complete block before it runs out of tail space. Rewinding to a positive target
before the sealed boundary (`len != 0 && len.saturating_sub(16) < sealed_len`) is refused with
`ERR_SEALED_REWIND` (`"KV rewind target precedes the sealed KV tail"`). Non-causal vision spans
(`ERR_VISION_NONCAUSAL`), `shrink_to` / `shrink_to_fit`, and `--context-shift`
are refused. Fast GPU paging uses the sealed-page format below.

For each temporal block, head, side, and channel, sum the 64 stored values in ascending
token order from positive zero, multiply by exactly `1/64`, and round to F16. Subtract
the widened F16 mean from each of the original 16-bit values. Apply the existing Block-H64
mask, butterfly, least-squares scale, and poison/zero-norm rules to each centered row.
`tq4` uses a 4-bit codebook on both sides, `tq-k4v2` uses 4-bit keys and 2-bit values,
and `tq-k3v2` uses 3-bit keys and 2-bit values. Each code occupies its width in an LSB-first
stream of U32 words. Scales remain F16. The 4-bit table is the existing TQ4 table. For
the smaller Lloyd-Max tables (same symmetric beta law), the binary32 literals are:

| Width | Positive centroids, ascending | Positive thresholds, ascending |
|---|---|---|
| 2 | `3d677c23 3e3fff2d` | `3df9de36` |
| 3 | `3cf99a82 3dc02b20 3e2a27e8 3e871fb9` | `3d7e91c0 3e051ebc 3e5c33ad` |

Mirror centroids by sign bit. Magnitude ties select the upper magnitude bin and both
zeros use the positive bins. Store a canonical NaN for a non-finite mean or scale.

Sealed attention rotates Q once and computes each sealed block's unrotated
`dot(q, mean_k)` once. Within that block, score each visible row as
`scale * (dot(rotated_q, decoded_k) + dot(q, mean_k))`. Dot products are
left folds in ascending channel order. Sinks and the tail use unrotated dot products.
Inkling 2 adds the relative score at bucket `min(pos - j, rel_width - 1)` after
scaling and starts the softmax with one zero-score, zero-value contribution. A visible
non-finite score poisons the output to canonical NaN. Future scores and future rows used
to compute a new block mean cannot poison an earlier query. T2 uses the owned exponential in the online
softmax. Scale both value accumulators and the current block's probability sum when
the maximum increases. At each sealed block boundary add `block_mass * mean_v` to
the unrotated accumulator. Inverse-rotate the rotated accumulator once, add the
unrotated accumulator, divide by the normalizer, and store in the activation dtype.
If a block completes in the current append, queries before its final position
read its visible rows from that call's original 16-bit input. Starting at the
block's final position, queries read its packed representation. This keeps the
block mean from depending on future positions and makes a prefill's seal
boundary independent of chunking. The cache releases the temporary input view
when it commits the new planes.
T2 sealing (`Prim::KvSealedMean`, `Prim::KvSealedEncode` → `kv_tq4_seal_mean_{f16,bf16}`,
`kv_tq4_seal_encode_{f16,bf16}`) and T2 attention (`Prim::KvSealedAttention(sealed::Attention { fast: false, .. })` →
`kv_tq4_sealed_attention_{f16,bf16,f32_kvf16,f32_kvbf16}` in `msl/kv_sealed_tq4.metal`,
`Domain::Tq4Kv`) are bitwise exact (0 ULP) between CPU (`reference::tq4`) and GPU and across
prefill chunkings.
Under `ExecMode::Fast` (`Domain::SealedTq4Fast`, `msl/fast/flash_decode_sealed_tq4_t1.metal`
and `flash_prefill_tq4_t1.metal`), `select_sealed_dispatch` routes `tq <= 16` to
`t1_tq4_sealed_decode_d{64,128,256,512}_*` (using the `p.tq == 1` specialization
`t1_tq4_sealed_decode_d128_f32_kvbf16_shared_dense` at `D = 128`, `F32` queries, and `BF16` KV;
`tq > 1` uses `t1_tq4_sealed_decode_d128_f32_kvbf16`; plus `t1_tq4_sealed_merge_d{64,128,256,512}_*`
when split) and `tq > 16` to `t1_tq4_sealed_prefill_d{64,128,256,512}_*`.
Prefill streams H64 channel tiles with F32 8×8 SIMD-group matrix accumulators.
Packed products use half operands for F16 queries and bfloat operands for BF16
queries on Apple9 or newer. Apple7 and Apple8 use half operands for BF16 queries.
F32 queries and dense products keep F32 operands. A threadgroup has 16 query
rows at D=64 and D=128, and 8 at D=256 and D=512. It computes scores and
softmax once for all output channels. The packed QK token tile has 32 keys
at D=64 and D=128, and 64 at D=256 and D=512, providing one 8×8 score
fragment per SIMD group. F32 QK tiles use 16 and 32 keys respectively.
Each query tile rotates once. D=64 retains it in threadgroup memory. Wider
queries use one preparatory dispatch and one activation-sized scratch buffer.
The QK loop stages each 64-channel query slice in threadgroup memory before
streaming its key tiles. Each key block updates a single F32 output accumulator
per query row. Packed PV residuals are inverse-rotated per H64 tile before
adding to the unrotated contribution.
Each row chooses the fresh or packed representation
at the original seal boundary. Future non-finite K and V rows are masked out before softmax
and PV; a causal tile containing non-finite values uses
scalar PV over its visible keys, and visible non-finite scores or poisoned meta scales produce
canonical NaN (`0x7fc00000` F32 / `0x7e00` F16 / `0x7fc0` BF16). Dense sink,
tail, fresh-row, and block-mean contributions stay unrotated at every width and
across decode split merge. Elementwise rescaling and causal masking preserve
the dense sink isolation check at 0 ULP.
For Gemma 4 Fast global attention with shared K/V projection, equal-width
codes, and H64-aligned rotary segments, a sealed row stores the rotated key
segments, common unrotated value channels, and rotated-channel values before
RoPE. At D=512 with 128 rotary channels this uses 640 packed channels instead
of 1024, before allocation rounding and accounting for the dense sink and tail.
With zero rotary channels the packed row width is D. On shared unrotated
channels the query is multiplied by the key-norm weight in F32 before the
H64 transform and the block-center dot product. Dense rows keep their original
K/V inputs. Exact mode uses the independent K/V format. High-position
(`pos >= 2048`) shared-plane logit differences against independent Fast planes
are bounded by `1e-3` for F16 and `1e-2` for BF16.
Sparse routing, asymmetric codecs and misaligned rotary segments use independent
packed planes. Independent `sealed::append`, CPU evaluation, or non-Fast / mismatched-weight
attention on a shared-plane layer fails closed with `Error::Unsupported`
(`"shared-plane sealed KV requires Fast Gemma 4 attention"`), and dyadic sparse attention fails
closed with `Error::Unsupported` (`"dyadic sparse attention does not support shared-plane sealed KV"`).
A shared v3 persisted layer
marks the V codec byte's high bit and stores the rotary half-width before
the planes. The V payload then contains its dense sink and tail, and restore
aliases the packed arrays from K (failing closed with `Error::Format`
`"KV state: dyadic sparse attention does not support shared-plane sealed KV"` if restored into
a `dyadic_sparse` cache).
T1 uses a base-2 exponential and has maximum absolute error versus T2 of
`1e-4` for F32 queries, `1e-3` for F16, and `1e-2` for BF16. Repeated T1
runs on the same inputs are bitwise identical. The numerical check for the
unquantized hoisted-dot identity uses maximum absolute error `1e-4`.

Fast decode runs 128 threads (4 SIMD groups) per threadgroup and shares each decoded key and value
across up to four GQA query rows at D=64 and D=128, and up to two at D=256. D=512 uses one query
row to keep register spills at zero. Four SIMD groups process keys in parallel (8 half-SIMD key
workers at D=64; 4 SIMD-group key workers at D=128, 256, and 512) and share
a softmax scale within each block. Long contexts use occupancy-aware
consecutive splits on 64-token block boundaries (`max_splits = ceil(256 / max(tg_rows, 1)).clamp(1, 64)`,
with a minimum of 1 block per split when `D == 512 || tg_rows <= 16`, else 2). The unrotated accumulator is
rescaled once per packed block and receives the block's weighted value mean.
Each split retains its maximum, normalizer, and both value accumulators, with
the optional Inkling 2 zero sink assigned to the first split. `t1_tq4_sealed_merge` (128 threads,
4 rows per threadgroup) merges nonempty
splits in ascending position order, using the T1 base-2 exponential to rescale
both inputs to the new maximum, and inverse-rotates once after the merge. Muse applies
its sigmoid gate after rounding the attention result and gate to activation
dtype, before the final store. All 45 `t1_tq4_sealed_{decode,prefill,merge}` pipelines (17 decode
including `t1_tq4_sealed_decode_d128_f32_kvbf16_shared_dense`, 16 prefill, 12 merge) have
zero register spills (`kernelRegisterSpill == false`) and stay within static threadgroup memory
limits (`<= 6 KiB` for `t1_tq4_sealed_decode_d128_f32_kvbf16_shared_dense`, `20 KiB` for the other
decode/merge pipelines, `16 KiB` for prefill). All 29 contiguous `t1_tq4_sealed_{decode,merge}`
pipelines are audited in `spillcheck --ratchet` (with all 17 decode pipelines ratcheted at
`kernelRegisterSpill = 0` and `kernelThreadInvariantRegisterSpill = 0` on Apple M3 Ultra). The 9
prefill query rotation pipelines (`t1_tq4_sealed_qrot_d{128,256,512}_{f16,bf16,f32}`) use zero
static threadgroup bytes and require zero spills.
Fast sealed attention also enforces the T1 logical endpoint cap (`u32::MAX - 1024`,
`check_t1_logical_endpoint`).
GPU dispatch fails closed with
`Error::Unsupported` if required threadgroup threads exceed the pipeline maximum
(`"{name}: {threads} threads per threadgroup, pipeline max {max_threads}"`) or if the split
partial buffer `rows * splits * 8 * (d + 1)` overflows or exceeds `max_buffer_length`
(`"sealed attention split buffer exceeds Metal allocation limit"`), and with `Error::Internal`
if K/V packed or mean capacities disagree (`"sealed KV K/V capacities disagree"`).
The prefill encoder validates the rotated-query buffer against the Metal
allocation limit (`"sealed prefill rotated query exceeds Metal allocation limit"`).

The F32 split-K gated output check uses maximum absolute error `1e-4`
against single-stream attention. The 20-turn coherence check uses mean
token-level `KL(P_bf16 || P_sealed)` ceilings of `0.05`, `0.10`, and
`0.25` nats for K4V4, K4V2, and K3V2. It also requires
`turn_20_kl <= 3.0 * max(turn_5_kl, 0.01)` and exact argmax agreement for
the verified sink-dependent turn with a fixed lowest-vocabulary-index tie rule.
The deterministic rollout projects attention through a fixed vocabulary head and feeds each
turn’s selected token into the next turn.

**Positions and RoPE.** A key is rotated once, at write, with its own absolute position, and is never
re-rotated: a key keeps its original RoPE position however far the window has moved. This is the classic
sliding-window semantics. StreamingLLM's variant, which re-positions the cached keys relative to the window
(rotating at read time, so sinks sit at positions 0..S-1 and window keys right after), is a different model
and is **not** implemented.

### Dyadic-Welford sparse sealed KV (T0 reference)

`DyadicLayerState` is an explicit CPU/F32 decode substrate for a committed, append-only
sealed KV prefix. Its inputs are pre-RoPE F32 queries, reconstructed post-RoPE keys, and
unrotated values. The caller supplies effective rotary frequencies and the pair layout.
By default, `KvCacheConfig::dyadic_sparse` is `None` and the model attention path
retains its existing dispatch; opt-in model-forward routing is defined under
[Model-forward sparse sealed KV](#model-forward-sparse-sealed-kv).

- A binary-carry forest covers the sealed prefix in whole 64-token blocks. Each node keeps
  F32 means of pre-RoPE K, unrotated V, and physical position, plus diagonal K M2. The
  population count is integer. Welford merge is deterministic, and inverse Welford
  clamps negative residual M2 to zero. Selected blocks contribute temporary moments as
  they are read for attention. Under legacy `SimHash`, the host state persists the
  dyadic forest, packed sign sketches, and per-head LRU route state (`routes`). Under
  default `Sub16` and `Sub16Group4`, T0 decode also persists `f32` block means
  (`blk_mean`, `[hkv, blocks, D]`) and `f32` 4×16-token post-RoPE key sub-means
  (`sub16`, `[hkv, blocks, 4, D]`) in `float_cache`; `DyadicLayerState::memory_bytes()`
  counts `self`, `rope`, `sketches`, `routes`, `nodes`, `route_rope`, and cached GPU
  arrays, and omits `float_cache`.
- The row reader decodes and inverse-Hadamard-rotates packed residuals before adding
  the block mean, then applies `R(-j)` to K only. The attention score rotates the
  pre-RoPE query by `R(t-j)` for a row and `R(t-p_bar)` for a summary. This uses
  physical positions across sinks, selected blocks, residual summaries, and the tail.
- `DyadicSparseConfig::new(top_k)` defaults to `DyadicRouterMode::Sub16`,
  `DyadicDeltaMode::Off`, `delta_max = 8.0`, and `tau_mass = 0.01`.
- Summary key means use pairwise Dirichlet attenuation
  `sin(m*theta/2)/(m*sin(theta/2))`, with unity for `m <= 1` or
  `abs(m*theta) < 1e-7`. Each summary contributes a softmax mass of
  `m * exp(logit - max)`. Under `DyadicDeltaMode::DiagClamped`, its scaled score
  includes `min(delta_max, (0.5 * scale^2) * sum(q_rel^2 * max(M2/m, 0)))` (unit
  variance gain, `delta_max = 8` by default). Values and value means stay unrotated.
  `DyadicDeltaMode::Off` (default) sets this correction to zero.
  `PhaseSmooth` adds `0.5 * (1 - gamma^2) * (k0^2 + k0_mate^2)` to
  the population variance before the query-weighted reduction. Here `gamma`
  is the pair's Dirichlet attenuation and `k0` is the undamped residual
  summary mean. Unrotated channels add zero.
- `PhaseSmooth` snapshots the online softmax maximum and mass after sinks and
  tail. For each summary, let `s1 = scale * dot + log(kept)` and
  `m_ref = max(m_anchor, s1)`. In that frame the summary mass fraction is
  `w0 = exp(s1 - m_ref) / (l_anchor * exp(m_anchor - m_ref) + exp(s1 - m_ref) + 1e-20)`.
  Multiply the phase-aware correction by `w0 / (w0 + tau_mass)` with
  finite positive `tau_mass` (default `0.01`; `try_with_tau_mass` refuses non-finite or `<= 0`
  with `Error::InvalidArgument("dyadic tau_mass must be finite and positive")`). Selected blocks do not influence
  the anchor, regardless of the split count. The overflow fixture allows a
  summary more than 90 nats above the anchor and requires finite output.
- **Block routing (`DyadicRouterMode::{Sub16, Sub16Group4, SimHash}`):**
  Route-group size `rgroup_size` (`resolve_rgroup_size`) aligns with the attend
  query tile `tile` (`4` at `D ∈ {64, 128}`, `2` at `D = 256`, `1` at `D = 512`):
  `Sub16` (default) uses `tile` when `tile | gqa` else `gqa` (`1:1` per-Q-head at
  `D = 512`; `TILE`-grouped otherwise); `Sub16Group4` uses `target = max(4, tile)`
  when `gqa >= target && target | gqa`, else `tile` when `tile | gqa`, else `gqa`
  (`4:1` GQA pooling at `D = 512` when `4 | gqa`); legacy `SimHash` uses `gqa`
  (one route list per KV head).
  - For `Sub16` and `Sub16Group4`, each 64-token sealed block yields four 16-token
    post-RoPE key sub-means. On T0 reference, each 16-row quarter accumulates the 16
    decoded packed key residuals in row order in `f32`, multiplies by `1/16`, applies
    inverse H64 (`tq4::h64_inverse`), adds the block mean (`blk_mean`), and retains
    `Vec<f32>` in `float_cache.sub16` through scoring (no `F16` cast; see T1 Metal
    below for the GPU `half` cast point). With post-RoPE query `q_post = R(pos) q_pre`,
    each query head scores block `b` by
    `s[qh, b] = max_{m in 0..4} (dot(q_post[qh], sub16[kv, b, m]) * scale)`, where T0
    evaluates `dot` with four `f32` FMA chains (`mul_add`) joined as
    `(s0 + s1) + (s2 + s3)`. When `rgroup_size == 1`, top-`k` selects directly on
    `s[qh, b]`. When `rgroup_size > 1`, T0 Tail-Anchored LSE-Max pooling first
    computes an intermediate `f32` resident LSE over the `16 + tail_len` exact
    sink/tail keys (scoring each row via the same 4-chain `f32` FMA dot `* scale` and
    accumulating `exp`/`sum`/`ln` in `f64`), then combines that `f32` resident LSE
    with all `blocks` block scores (`add_log_len = false`) via `f64` `exp`/`sum`/`ln`
    rounded to `f32` `lse[qh]`, and scores each block for the route group by
    `max_{qh in group} (s[qh, b] - lse[qh])`. Ties favor the earlier physical block,
    and selected block IDs are sorted ascending and consumed in physical order.
  - For legacy `SimHash`, the same low-frequency pair mask (`theta * 63 < pi/2`)
    and Walsh transform, including the cross-tile butterfly over complete H64
    tiles, apply to keys and queries. Packed sign agreement uses the maximum
    signed dot across the KV head's query group. Ties favor the earlier physical
    block. The per-head LRU keeps up to `2*top_k` blocks, capped at 128.
    Simultaneous selections favor lower block IDs when the LRU is full. Each
    step smooths the selected set's hit rate into `pi` with weight `1/8`, and
    the next step adds `D*(1-pi)/4` to resident blocks after the first selection.
    Selected rows are consumed in physical order.

Forward moment merge and inverse downdate have absolute test bounds of
`< 1e-5` and `< 1e-4`, respectively. Selecting all sealed blocks gives zero
residual mass and matches explicit full-context F32 attention on the same
reconstructed rows to `< 1e-5`. The phase damping fixture reduces phase error by
more than 5x. In the 36-layer, 8-KV-head, `D = 128`, 2,048-sealed-block metadata
budget fixture (`dyadic_metadata_budget_qwen3_8b_128k`), the counted host
metadata—dyadic forest, packed sign sketches (`9 MiB`), rotary tables, and
per-head LRU route state, without decoding or populating `float_cache` (or GPU
caches)—is at most `16 MiB` via `memory_bytes()`. Under default T0 `Sub16`
decode, `float_cache.sub16` alone adds `1,152 MiB` (`36 * 8 * 2048 * 4 * 128 * 4`
bytes) and `float_cache.blk_mean` adds `288 MiB` at that geometry, neither
counted by `memory_bytes()`. The sealed T2 contract above still applies.

### Dyadic-Welford sparse sealed KV (T1 Metal decode)

The opt-in `DyadicLayerState::try_decode_metal` API consumes committed GPU
sealed planes and evaluates the Metal output eagerly. Model-forward integration
below shares the same encoder without eager evaluation, and CLI / serve / router
wiring exposes it via `--kv-sparse-top-k N` / `kv_sparse_top_k`
([CLI reference](../CLI_REFERENCE.md#11-rustymetal-generate-cli-reference)). It
uses the caller's attention scale for both the
score and the `0.5 * scale^2` variance factor. The T0 convenience entry point
uses `rsqrt(D)`; its scaled entry point uses the caller's scale. Both consume
pre-RoPE queries and the same physical positions, sealed block IDs, and
sequence-owned metadata. `DyadicLayerState` precomputes the host RoPE pair table (`route_rope`) once at
construction and uploads it as `gpu_rope`. On GPU, `sync_gpu` starts from the
earliest missing block across the host summary state and required GPU caches—
`first = min(old, bm_old)` for `SimHash`, or `min(old, bm_old, sub16_old)` for
`Sub16` / `Sub16Group4`—and dispatches the single-pass `t1_tq4_dyadic_sync_range`
kernel (`dyadic_sub16_t1.metal`, `Prim::KvSealedAttention` with
`SUB16_SYNC_INPUT_COUNT = 7` inputs, `D / 4` threads per sealed block) over
`[first..blocks)`. After a summary-sidecar load (`snapshot.rs`, which restores
host `nodes` and `sketches` with empty GPU caches), the first `sync_gpu`
therefore backfills the entire sealed range `[0..blocks)` into the missing GPU
caches with no host refold (`blocks > old` is false). Inside each 64-row block,
`t1_tq4_dyadic_sync_range` unpacks each K residual, applies inverse H64 and adds
the block center `kc`, applies inverse RoPE at `-float(16 + 64 * b + j)`, and
updates `f32` running Welford `(kmean, km2)`; for V it maintains an `f32` running
mean `vrot` in codec coordinates across the 64 rows and applies one inverse H64
plus `means_v` center addition at block end; for each 16-row quarter it scales
the `f32` residual sum by `0.0625f`, applies inverse H64, adds `kc`, and **rounds
to `half` (`F16`)** when writing `sub16_out`. `sync_gpu` appends the `F32`
`(kmean, km2, vmean)` block moments into `gpu_block_moments` (`[hkv, cap, 3, D]`,
power-of-two capacity `>= 64`) in all modes, appends the `F16` sub-means into
`gpu_sub16` (`[hkv, cap, 4, D]`, power-of-two capacity `>= 64`) only for `Sub16`
and `Sub16Group4` (`SimHash` skips persisting `gpu_sub16`), and reads back only
the newly sealed per-block moments (`old..blocks`) to fold into the host dyadic
summary forest (`nodes`) and sign sketches (`sketches`). `DyadicLayerState` also
caches the packed forest buffer `gpu_moments`, the GPU node layout `gpu_layout`,
and (for legacy `SimHash`) `gpu_sketches`, refreshing them when the sealed block
count grows. `memory_bytes()` accounts for the host forest, sketches, routes,
pair table, and all cached GPU arrays, omitting `float_cache`.

The Metal schedule uses an F32 scale and mass per query head and at most 17
active summary nodes. `t1_tq4_dyadic_attend` (`INPUT_COUNT = 16`, 44-byte
`RxDyadicAttn` packing `splits` and `rgroup_size` into `splits_rgroup` plus
`block_moments_cap`) reads cached per-block moments directly from
`gpu_block_moments` (`buffer(17)`) indexed by `ids[j]` inside
`t1_dyadic_residual`, eliminating any per-token block-moments dispatch or
scratch allocation. The attend tile uses four channels per lane and shares
packed key and value loads across query heads, with every threadgroup sharing
one route list (`rgroup = kv * (gqa / rgroup_size) + slot / rgroup_size`). It
uses precise Metal sine and cosine for query and summary rotations. Split zero
attends the sinks, tail, and residual summaries (using each selected block's
physical midpoint `16 + 64 * id + 31.5` as its position mean). An untouched node
uses its stored moments directly, and a completely selected node contributes no
summary. Other splits attend disjoint intervals of selected blocks in physical
order. Each query group owns four channels per lane. For tiles with multiple
query groups, the producing SIMD groups unpack each packed K/V row once and
share partial scores and decoded V through threadgroup memory.

For `Sub16` and `Sub16Group4`, GPU routing (`Prim::KvSealedAttention` with
`SUB16_ROUTE_INPUT_COUNT = 5` inputs, output `[route_groups, 130 + k]`) fails
closed with `Error::Unsupported("dyadic sub16 Metal router supports top_k <= 128 or top_k >= blocks")`
when `128 < k < blocks`. When `k == blocks`, `t1_tq4_dyadic_pool_lse` emits
`0..k` directly (zeroing the 130-word header). Otherwise it runs: (1)
`t1_tq4_dyadic_score_sub16_kv` (`Q_CHUNK = 8`, `BLOCKS_PER_TG = 64`, grid
`(hkv, ceil(blocks / 64), 1)`), loading each block's 4×16-token `half` (`F16`)
sub-means once per KV head across up to 8 Q heads (cast to `half` during sync
before scoring, which can affect selection near ties), accumulating per-lane
`float4` `dot` sums (`c = lane * 4; c < D; c += 128`), reducing via `simd_sum`,
multiplying by `scale`, and taking the per-Q-head max over the 4 quarters; (2)
when `rgroup_size > 1`, `t1_tq4_dyadic_res_lse` (grid `hq`), scoring the
`16 + tail_len` exact resident sink+tail keys with the same per-lane `float4`
`dot` + `simd_sum * scale` schedule and computing a single `f32` log-sum-exp
over resident and block scores together via the T1 base-2 exponential
(`t1_seal_alpha`) and `m_all + fast::log(max(total, 1e-30f))`; and (3)
`t1_tq4_dyadic_pool_lse` (grid `route_groups`, 1792-block tiles), pooling
`scores_in[qh, b] - lse_in[qh]` when `rgroup_size > 1` (or raw
`scores_in[rgroup, b]` when `rgroup_size == 1`), selecting top-`k` with
earlier-block tie-breaks, and writing sorted ascending block IDs into
`out[130..130 + k]`.

Each split keeps four unrotated and four H64 value accumulators per lane in
registers. It computes the key-center score once per query and block. The existing
sealed merge combines their F32 softmax maxima, masses, and accumulators before
inverse-transforming the H64 contribution once. Any active non-finite operand
or score poisons the query row with the dtype's canonical NaN, including when
only one split encounters it.

In the T1-to-T0 decode parity fixtures (`dyadic/metal_tests.rs`), maximum
absolute decode output error is bounded by `1e-4` F32, `1e-3` F16, and `1e-2`
BF16 across `Sub16`, `Sub16Group4`, and `SimHash` (these fixtures assert decode
output error on their tested cases rather than identical router score or route
bits). The full-selection fixture (`dyadic_metal_full_selection_matches_dense_sealed_t1`)
asserts the same `1e-4` F32 and `1e-3` F16 bounds against dense sealed T1.
`flash_decode_dyadic_tq4_t1.metal` and `dyadic_sub16_t1.metal` bind immutable
parameter structs through `device const` (staging `RxDyadicAttn` and `pi_mask`
in threadgroup memory and keeping codec widths/scaling and route dimensions in
locals) so all 65 contiguous dyadic pipelines in `Domain::SealedTq4Fast` (12
`t1_tq4_dyadic_route_*`, 12 `t1_tq4_dyadic_score_sub16_kv_*`, 8
`t1_tq4_dyadic_sync_range_*`, 16 `t1_tq4_dyadic_attend_*`, 16
`t1_tq4_dyadic_res_lse_*`, and 1 `t1_tq4_dyadic_pool_lse`) report both
`kernelRegisterSpill = 0` and `kernelThreadInvariantRegisterSpill = 0` in
`spillcheck` (`staticThreadgroupMemoryLength <= 16 KiB` in `spillcheck`;
per-family unit-test bounds are `<= 12 KiB` for `t1_tq4_dyadic_route_*` and
`t1_tq4_dyadic_pool_lse`, `<= 16 KiB` for `t1_tq4_dyadic_score_sub16_kv_*`,
`<= 3,584 B` for `t1_tq4_dyadic_sync_range_*`, `<= 4 KiB` for
`t1_tq4_dyadic_res_lse_*`, and `<= 3,174 B` for `t1_tq4_dyadic_attend_*`).
Split zero reuses the query tile's memory to stage the undamped key means for
phase variance. The sparse cache config requires a positive block budget, sealed
KV, and Fast execution. Default sealed dispatch keeps its existing FP contract.

The teacher-forced `kv_quality --decode-after` ablation feeds individual tokens
after the prefill boundary. Its sparse modes target an absolute difference of
at most `0.0005` in mean decision-token KL and `0.005` in perplexity against T2.

### Model-forward sparse sealed KV

An opted-in cache (`KvCacheConfig::dyadic_sparse = Some(...)`) uses the sparse Metal decoder
for eligible single-token global attention in the `Standard`, `Qwen35Hybrid`, `MiniCpm5`,
`Gemma4`, and `MuseGlimmer` forward paths. Eligibility (`KvCache::dyadic_step`) requires
`t == 1`, no active speculative verification or capture (`!in_spec_verify && !capture_spec_steps`),
`len >= SINK_ROWS + SEAL_ROWS` (`80`), and `(len - SINK_ROWS + 1) % SEAL_ROWS != 0`. The
ordinary sealed kernels handle prefill, speculative verification, an empty sealed middle region
(`old.sealed_len == 0`), a sealing boundary (`old.sealed_len != new.sealed_len`), unevaluated
committed packed planes (`qs`, `meta`, or `blk_mean`), Gemma 4 forwards with non-empty
`img_spans`, and the default cache (`dyadic_sparse = None`). Hybrid sliding-window layers retain
their existing 16-bit ring schedule.

Sparse decode routes from pre-RoPE Q (and generic Q/K-norm attention skips
`try_fast_qkv_rms_norm_rope_if_eligible` when `cache.dyadic_step(t)` is true so
pre-RoPE queries stay available). Partial rotary layouts keep their
nonrotary features, YaRN scales rotary Q features by its attention factor,
and Mistral3 applies its query temperature. Gemma 4 uses its global rotary
frequencies and unit attention scale. Shared Gemma layers reuse the donor's GPU sub-means (`gpu_sub16`), cached block
moments (`gpu_block_moments`), sketches, host forest moments, and immutable GPU
metadata while keeping separate route histories. Muse uses NoPE for
global layers and applies its attention gate after the sparse output (skipping
fused gated decode on sparse steps).

Sealing steps build a lazy dense graph so packed writes can donate after the
graph-undo snapshot drops. Other sparse steps use a functional Metal route
operation over pre-RoPE Q and immutable GPU summaries (`gpu_sub16` for default
`Sub16` / `Sub16Group4`, or head-major `gpu_sketches` for legacy `SimHash`) and
return a pending Metal output under the enclosing graph-undo transaction. Each
step produces a fresh route buffer with ascending selected IDs (and the next LRU
state for `SimHash`). For `SimHash`, a non-finite Walsh component contributes a
zero sign bit, the H64 outputs feed a cross-tile Walsh butterfly in ascending
stride order (zero, one, two or three stages for 64, 128, 256 and 512 channels,
computing low + high and low - high; the residual codec keeps its original
block-local rotation), and budgets `128 < k < blocks` fall back to the host
reference (which reads queries on the host and can evaluate earlier attention
outputs and incur copy-on-write in the 16-bit tail or sliding-window ring). For
`Sub16` and `Sub16Group4`, `128 < k < blocks` fails closed with
`Error::Unsupported`. Selecting all blocks emits their IDs directly in all modes.

Missing or newly sealed blocks are synchronized on GPU in one pass (`sync_gpu` ->
`t1_tq4_dyadic_sync_range`), starting from the earliest missing block across host
summaries and required GPU caches (so post-sidecar load with empty GPU caches
backfills `[0..blocks)` without refolding host nodes), persisting
`gpu_block_moments` in all modes and `gpu_sub16` for `Sub16` / `Sub16Group4`
(`SimHash` skips persisting `gpu_sub16`), and folding only newly sealed blocks
(`old..blocks`) into the host dyadic forest and sign sketches. Metal reuses the
uploaded sub-means, block moments, forest
moments, layout, sketches, and pair table across steps. A pending route
whose attention graph has yet to evaluate is discarded before the next step
and when capturing or exporting a prefix.
The forest and route history are derived state and are absent
from checkpoints, the v3 wire format, and `model_fingerprint` (which matches
`dyadic_sparse = None`). Rollback (`rollback`, `restore_graph_undo`), cache
reset, `read_state_versioned`, and imported/adopted shared prefixes discard the
metadata. A positive rewind through the tail (`0 < keep < len`) resets route
history and preserves the packed host summaries and immutable `gpu_sub16`,
`gpu_block_moments`, `gpu_sketches`, `gpu_moments`, and `gpu_rope` buffers.
Rewinding to `0` discards all metadata.

**Fail-closed refusals:**
- Cache creation (`DyadicCache::for_model`, before `KvCacheConfig::validate`): refuses
  Inkling 2 (`Error::Unsupported`: relative-bias attention), non-sealed `quant` or models failing
  `supports_sealed` (`Error::Unsupported`), `exec_mode != ExecMode::Fast || device != Device::Gpu`
  (`Error::Unsupported`), `Scaling::Dynamic` NTK RoPE (`Error::Unsupported`), and non-finite or
  non-positive rotary attention factors, invalid Gemma 4 global frequency divisors, or invalid
  rotary frequencies/dims validated upfront via `DyadicRope::try_new`
  (`Error::InvalidArgument`); `KvCacheConfig::validate` also requires `top_k >= 1` and a sealed
  `quant`.
- Forward time (`KvCache::check_dyadic_forward`): refuses `!fast` and `has_mm_positions()`
  (multi-axis vision RoPE positions) with `Error::Unsupported`.
- Draft/MTP isolation: `KvCacheConfig::for_draft()` clears `dyadic_sparse` to `None`, and
  `reject_tq4_draft_or_mtp` rejects any config with `dyadic_sparse.is_some()` with
  `ERR_DRAFT_MTP_TQ4`.

### Classic absorbed MLA sparse KV (T0 reference and T1 decode)

`--kv-sparse-top-k N` admits a positive block budget on the unquantised Classic MLA
latent cache (`is_classic_mla`: `DeepSeek2` or `GLM-5` without `deepseek41`,
`kvcache/tq4/load.rs`). The Fast decode geometry is one KV head, 512 content channels and 64
rotary channels, with `SINK = 16` exact initial sink rows and `PAGE = 64` rows per middle page.
At decode, `len` is the prefix length before appending the current query row, so the
router sees `len.saturating_sub(16) / 64` complete pages. The first 16 rows, incomplete
middle-page remainder, and current row are exact. The GPU sealer counts complete pages
in the updated latent view, including a page closed by the current row. That page
becomes routable on the next decode step. Prefill (`q.shape()[2] != 1`) uses dense
attention and seals complete pages as they close. Speculative verification (`in_spec_verify`),
spec-step capture (`capture_spec_steps`), and multimodal-position caches (`has_mm_positions`)
bypass both sparse attention and page sealing. `nn/batch_decode.rs` disables
multi-slot fused batched decode on `DeepSeek2`/`GLM-5` when any slot enables `dyadic_sparse`.
`mla_sparse_step` also uses dense attention when the routable page count is at most `top_k`.
The MLA `tq4` and `tq-k8v4` load-time bypass preserves the sparse budget and the latent
storage dtype. GLM layers with trained
DSA indexers (`has_trained_dsa_indexer`) or looped two-bank attention (`loop_cfg.is_some()`),
dynamic NTK RoPE scaling (`Scaling::Dynamic`) on non-`mla_nope` layers, non-`512+64` latent
geometries, and DeepSeek V4.1 CSA2 (`"deepseek41: CSA2 refuses --kv-sparse-top-k"`) are refused
fail-closed (`kvcache/tq4/load.rs`, `offload/cli/kv_load.rs`).

Only the content mean contributes to the 64-byte page sketch. The signed Walsh
transform first folds the six within-tile axes and then the three axes across 64-channel
tiles. A transformed finite value at least zero sets its bit, including `-0.0`.
A non-finite content input yields an all-zero sketch. Query heads route in
independent tiles of `16` when `heads >= 64` and `8` otherwise (`mla/dyadic/mod.rs`).
A page's score is the largest sign agreement among heads in that tile. The descending key is
`(matches << 20) | block_id`. Selected pages are attended in ascending physical order.

T0 keeps the scalar binary-carry forest with F32 means and diagonal M2 of the 512 content
channels and 64 inverse-rotated positional channels, plus integer mass and F32
position mean (4,616 bytes of payload per node, `MOMENT = 1154` 32-bit words). T0 uses
forward Welford for selected rows in physical order, followed by a monoid remainder,
or a forward reduction of retained pages under the small-node guard below.
`Prim::MlaDyadicSeal` runs `t1_mla_page_moments_{f32,f16,bf16}` in one threadgroup
per newly complete page and batch row. It visits rows in ascending order, inverse-rotates
each positional pair and divides by the RoPE attention factor before applying Welford.
Per channel, `delta = x - mean`, `mean = fma(1 / n, delta, mean)`, and
`M2 = fma(delta, x - mean, M2)` use the updated mean in the last step. Each record
has 1,152 F32 leaf moment words, 16 U32 sketch words, and 1,152 F32 internal-node
moment words (`2,320` words or `9,280` bytes). For a binary span starting at page
`start`, the internal node occupies the record at `start + pages / 2 - 1`.
`t1_mla_dyadic_tree_merge` dispatches newly completed levels from shortest to longest.
For equal-mass siblings it stores `0.5 * (mu_L + mu_R)` and
`fma(N_child / 2, (mu_L - mu_R)^2, M2_L + M2_R)`. When the evaluator can donate
the prior tree at the same shape, sealed records stay in place. Otherwise
`t1_mla_dyadic_tree_copy` copies them into the new tree.

For each dyadic node, query-head tile, and 32-channel tile, T1 reduces page means and
centered M2 with weight 64 per page. Four SIMD groups each visit every fourth page
of the relevant list and combine partial sums as `(s0 + s1) + (s2 + s3)`. When the
retained page count is at most the selected page count and at most 16, both tiers
reduce only the retained pages to avoid cancellation from subtracting large selected
moments. The retained mean is `sum(mu_p) / kept` and
`M2_K = sum(M2_p + 64 * (mu_p - mu_K)^2)`. Otherwise, if
`B` is the full node, `S` the selected rows and `K` the retained rows, T1 computes
`mu_K = mu_B + (N_S / N_K) * (mu_B - mu_S)` and
`M2_K = max(0, M2_B - M2_S - (N_B * N_S / N_K) * (mu_B - mu_S)^2)`.
After either reduction, finite negative M2 clamps to zero and non-finite M2 becomes
a canonical NaN. T1 copies the stored moments as-is when no pages are selected in
a node. An empty retained node contributes zero mass. T1 and the guarded T0 path
sum the integer offsets of retained pages relative to `start`. With quotient `q`
and remainder `r` of this sum divided by the retained page count `kept`, the centroid is
`fma(F32(r) / F32(kept), 64, F32(16 + (start + q) * 64) + 31.5)`.
The content mean also supplies the compressed value. The retained mass is exact.
Each retained positional mean is rotated at its retained
position mean and damped by the Dirichlet factor. The supported middle-page
count is capped at 65,535 (`MAX_BLOCKS = (1 << 16) - 1`). Rotary frequencies are stored as two F32 parts in
cycles. Both tiers recover the rounding residual of the high-part product with
an explicit FMA and reduce the resulting phase before evaluating trigonometry,
including the Dirichlet numerator at both harmonics. The rotary score variance includes
the phase dispersion of the mean at the first and second angular harmonics.
The diagonal content and positional cumulants add half the scaled variance,
clipped at `[0.0, 8.0]` nats.

Exact sinks and tail establish the softmax score anchor. A summary's mass
is its retained count times its exponential score and the rational gate
`w0 / (w0 + 0.01)`, where `w0 = exp(score - anchor)`. The gate is evaluated in
ratio form with a branch on the sign of the score difference and truncates
`exp(-gap)` to zero for `gap > 88` nats. The running-maximum merge also exponentiates
only non-positive score differences. Exact rows and residual summaries account for
every visible row before applying score-dependent softmax weights.

Sparse decode uses `Prim::FastMlaAttention` (`dv = 512`, `offset = budget`, profiler
label `t1_mla_dyadic_attn`) and rounds the scale to the query dtype. Its T0 reference
takes `[q, kv, sketches, forest, coeff]`; T1 takes `[q, kv, packed_tree, coeff]`.
Supported (query, latent) pairs are (F32, F32), (F32, F16), (F32, BF16), (F16, F16)
and (BF16, BF16). On Apple9 and newer, T1 uses native matrix gather for
F16 and BF16 latents with matching or F32 queries when both matrix capabilities
(`simdgroup_f16_f32` and `simdgroup_bf16`) are present and the latent offset and batch
stride are each a multiple of eight elements. Other supported cases use scalar gather.
Query elements load individually. Each threadgroup owns eight query heads and
processes eight rows per softmax update from virtual pages ordered as sinks, selected
pages, and tail. It stages each key tile once from device memory, then loads its
fragments from threadgroup memory for each matrix product. Within each 64-channel
stripe, the even and odd 8-channel fragments form two independent 32-channel
dot-product chains. Each chain is folded in stripe index order, then the two
results are added before scaling. After the value-multiply loop, a SIMD-group
barrier orders the last slab reads before the next tile overwrites that slab.
With `V = budget + 2` and `T = ceil(heads / 8) * batch`, each split owns up to
`ceil(V / max(floor(192 / T), 1))` virtual pages. The four-SIMD-group
scalar path uses one split for budgets up to 2, two through 8 and four above 8.
Both paths reduce the valid sinks and tail peaks across splits, and merge all
unnormalized exact partials before folding each retained summary into the common
denominator and dividing once. The moments dispatch computes the centroid's
rotary factors once per route tile and node using the same phase and damping
expressions as the per-head summary. Non-finite exact scores or values, retained
summary values or variances, and non-finite accumulated outputs poison the entire
query head with canonical NaNs in its output dtype. Exact input and score poison
propagates even when a split receives zero weight. An overflowing split numerator
enters the merge only when its scale is positive. If the scalar SIMD-group fold
produces a non-finite numerator from finite inputs and scores, the split replays
its exact rows in order before the merge. All 24 sparse MLA T1 kernels are registered in
`Domain::FastAttn`. Dispatch enforces `staticThreadgroupMemoryLength <= 16 KiB`,
and `spillcheck` checks the static memory cap and both Metal register-spill flags
for the 21 `t1_mla_dyadic_*` and three `t1_mla_page_moments_*` kernels on hardware
with BF16 matrix support. Without it the inventory omits the two BF16-latent matrix kernels.
Runtime parameters use the device address space. Tree copy and merge, and final attention
merge, stage their common parameters once per threadgroup to avoid uniform register spills.

The routing tests compare selected page IDs exactly with the scalar reference.
The T1-to-T0 parity tests use maximum absolute error thresholds of 1e-4 in F32,
1e-3 in F16, and 1e-2 in BF16. Full-selection tests compare sparse and dense MLA
with thresholds of 1e-4 in F32 and 1e-3 in F16.
[Parity and reflection tests](../../crates/rustymetal/src/mla/dyadic/tests.rs)

`Prim::MlaDyadicReady` aliases the latent view and makes it depend on a newly
sealed tree, including during non-absorbed DeepSeek2 prefill. `KvCache::eval_arrays`
evaluates the latent cache and sparse GPU tree and coefficients together during
model chunked prefill, cooperative server prefill, reasoning replay, and cache
checkpoint and rewind operations. Rollback or shortening the cached prefix drops
derived sparse state. Persisted latent caches omit it, and eligible GPU forwards
rebuild it on demand from the retained prefix.
[Seal and decode](../../crates/rustymetal/src/mla/dyadic/mod.rs) ·
[Cache evaluation](../../crates/rustymetal/src/kvcache/mla_sparse.rs) ·
[Cooperative prefill](../../crates/rustymetal/src/serve/radix.rs) ·
[Reasoning replay](../../crates/rustymetal/src/serve/chat/reasoning_replay.rs)

Cache accounting deduplicates derived buffers by `Arc<Storage>`. Runtime estimates
charge each eligible latent layer 145 bytes per token for packed records. Estimated
resident metadata is zero below 80 context rows. At 80 rows and above it is
`bucket(pages * 9,280) + bucket(82 * 4)`, where `pages` is
`min(65,535, capacity.saturating_sub(16) / 64)`. The metadata capacity uses
`max(256, rows_at(context))` in DeepSeek2 and `max(256, rows_at(max(context, reserve)))`
in GLM-5.
[Metadata estimate](../../crates/rustymetal/src/mla/dyadic/mod.rs) ·
[DeepSeek2 estimate](../../crates/rustymetal/src/deepseek2.rs) ·
[GLM-5 estimate](../../crates/rustymetal/src/glm5/kv_estimate.rs)

### Persisted GLM-5 DSA indexer keys

For `kpool > 1` (the GLM-5.3 pool path),
`qwen4_idx_k` / `Glm5MtpState::idx_k` stores raw projected `F32` keys and `qwen4_idx_pool` /
`idx_pool` stores the pool keys, normalized when configured and then rotated. For `kpool == 1`,
`qwen4_idx_k` / `Glm5MtpState::idx_k` stores `[B, cap, D]` `F32` keys normalized when configured
and rotated on append. The allocation target is `max(64, next_power_of_two(offset + T_q))`, and
`idx_pool` stays empty. Positive `Glm5MtpState::rewind_kv` retains key and MLA capacity, clears
`idx_pool`, and uses `meta.lens[m]` as the exclusive visibility and append boundary. Rewind to
zero drops all three stores. See the [GLM-5 indexer contract](../FP_CONTRACT_GLM5.md).

`model_fingerprint` adds `;glm5_idx_k=rot_v1` when any loaded GLM-5 main or MTP indexer has
`kpool == 1`. On restore, a `kpool == 1` layer or block with an indexer refuses `idx_pool`.
Each present MLA latent store must have shape `[B, 1, cap, kv_lora_rank + qk_rope_head_dim]`,
with `B >= 1` and `cap >= len`. With that store present and `len > 0`, an index-producing
main layer or an MTP block must have `idx_k`. Any present `idx_k` must be rank-3 `F32`, with
capacity at least `len` and last dimension equal to the indexer head dimension. Its batch
must equal the latent batch when MLA storage is present. `len` is the main cache's logical
length or the MTP block's own length. Violations return `Error::Format`.
[Hydration validators](../../crates/rustymetal/src/glm5/validate.rs)

### Shared radix KV trunk

For eligible full unquantised native-`F16` uniform GQA caches, a shared prefix of at least
128 tokens can adopt an immutable `SharedKvTrunk` backed by evaluated, head-strided K/V.
Each slot appends to private tail planes. Rewind to a positive position at or inside the
trunk clamps that slot's logical trunk length and clears its tail. Rewind to zero releases
the slot's trunk reference and clears its tail. `stores()` and `planes()` lazily materialise
the full logical K/V rows for inspection. Saving writes the logical rows in prefix-to-tail
order. Context shift materialises those rows before rotating and replacing the cache.
Radix prefix exports (`export_shared_prefix`, `export_shared_from_snapshot`, and
`export_shared_stateless_at` via `export_shared_snapshot` / `export_shared_layers_at`)
return empty layer slots (`vec![None; n]`) and omit `qwen4_idx_k`, `mla_kv`, and
`qwen4_idx_pool` when `prefix_len == 0`. For positive-length exports (`prefix_len > 0`),
over-allocated full-attention (`LayerLayout::Full`) floating-point K/V planes and
auxiliary `qwen4_idx_k` / `mla_kv` stores whose sequence axis (`-2`) exceeds `prefix_len`
are compacted by copying and evaluating `0..prefix_len` (`trim_prefix_rows`); stores
already at physical length `<= prefix_len` (including an existing `SharedKvTrunk` of
matching length) are reused without copying, while SWA ring layers (`LayerLayout::Ring`)
and `qwen4_idx_pool` keep their physical buffers.
[Shared trunk implementation](../../crates/rustymetal/src/kvcache/shared_trunk.rs) · [Attention dispatch and reduction](attention.md#fast-split-k-radix-trunk-mma-radix_trunk_t1metal-t1-only)

### GLM-5.4 `glm_loop` 106-slot KV storage and Two-Bank Sparse MLA

Looped `Glm5Next` models allocate
`cache_slots = num_layers + (loop_cycles - 1) * (loop_end - loop_start)` logical KV slots (`106`
for `78` physical layers with `26..54` looped twice): Prelude `0..26`, Pass 1 `26..54`, Pass 2
`54..82`, Coda `82..106` (`Glm5Config::physical_layer_for_slot` maps each logical slot back to its
physical layer in lockstep with `glm5::loop_core::exec_schedule`). DSA in Pass 2 and later skips the indexer. Each pass reads the paired Pass-1
snapshot and appends its own latent rows via `KvCache::mla_append(slot)`. On persisted restore
(`validate_hydrated_idx_cache`), each later-pass DSA slot must omit `idx_k` and `idx_pool`.
A populated cache (`len > 0`) must provide `mla_kv` with shape
`[B >= 1, 1, cap >= len, kv_lora_rank + qk_rope_head_dim]`. Empty caches may omit that store.
A missing required store, a malformed shape, or an indexer store in these slots returns
`Error::Format`.

The runtime estimate includes the flat Pass-2 backing in peak bytes even though
the second bank attends within a window. See the [GLM-5 runtime KV estimate](../FP_CONTRACT_GLM5.md#runtime-kv-memory-estimate).

At attend time, Pass 2 slices `kv_p2_active = active.try_slice(2, swa_lo, offset + t)`
where `swa_lo = offset.saturating_sub(W - 1)` (length `<= (W - 1) + T_q`, never trimmed to `W` before
attention when `T_q > W`). Causal indexer pool/key selection (`glm5::kpool`, `Prim::QsaSelect`)
ranks strictly visible positions `0..nv` (`nv = min((offset + i + 1) / kpool, n_pool)`) so
causally-excluded future entries never enter Top-K and never outrank visible `NaN`s.
`dsa_two_bank_sparse_mla` concatenates fixed-`W` `[Bank 2 (W) || Bank 1 (K1)]`
without cross-bank deduplication. Bank 2 occupies the first `W` lanes and holds strict causal
SWA positions `max(0, q - (W - 1)) <= k <= q` in ascending order followed by masked sentinels. Bank 1 begins at logical lane `W`
and gathers Pass 1’s supplied indices in order. The operator
masks out-of-range and future Bank-1 entries. It widens both bank inputs and each query chunk
to `F32`, computes scaled scores, and applies a joint softmax with masked scores set to `-Inf`.
It explicitly sets masked `V` rows to `+0.0` before `probs @ V_cat`. A subsequent `F32` add of
`+0.0` changes `-0.0` to `+0.0` and stores a canonical NaN for any NaN result.
The `F32` `W_UV` up-projection runs before the single cast to query dtype. Regression fixtures
cover signed-zero invariance under different trailing sentinel counts, 0-ULP CPU/GPU parity,
`200+200+1+1+1` versus `403` prefill, and batched versus single-slot forward. The operator refuses a Bank-1 length or
`offset + T_q` above `2^24`, the exact position range used for F32 comparisons.

**Chunk scratch vs full-prefix staging budget (`sparse_mla_q_chunk`):**
`q_c = (32 MiB / bytes_per_q).clamp(1, T_q)` uses `32 MiB` as the per-chunk sizing target with a
`q_c >= 1` single-query floor (so valid extreme shapes such as `W = 8192` execute at `q_c = 1`
rather than refusing). Its estimate counts the following per-chunk `F32` buffers: Bank-1/Bank-2
gathers + `Concat` output (`2 * K_tot * D_k`, or `1 * K_sel * D_k` for single-bank `dsa_sparse_mla`),
masked `V` (`K_tot * D_v`), score/prob buffers (`4 * H * K_tot`), and chunk `Q`/`O` (`H * (D_k +
2 * D_v)` for Two-Bank including the `+0.0f32` canonicalization output, `H * (D_k + D_v)` for
single-bank). At full GLM-5.4 width (`H=64, Dk=576, Dv=512, W=128, K1=2048 -> K_tot=2176`),
`bytes_per_q = 16.33 MiB` gives `q_c = 1` (`16.33 MiB <= 32 MiB` live chunk scratch). Multi-chunk
loops (`T_q > q_c`) realize each chunk output (`o_c.eval()`) at the chunk boundary so per-chunk
scratch can be released before the next chunk. Per-sequence staging outside this estimate includes
`kv1_pad: [T_kv + 1, D_k]` and `kv2_pad: [T_swa_slice + 1, D_k]` in `F32`, and the Bank-1
position table `[T_kv + 1, 1]`. At `D_k = 576`, each padded KV row takes `2.25 KiB`.
The estimate covers neither retained chunk results nor the full-call allocation peak.
[Two-Bank Sparse MLA](../../crates/rustymetal/src/mla/two_bank.rs) · Evidence: `tests/glm54_loop`.

### MTP hidden-state capture

When MTP capture is enabled, cached forward retains hidden rows for all input tokens, including
when the caller requests only the last logits. Chunked forward evaluates and concatenates the
captures in token order, and restores the prior capture if the call fails. The shared batched
decoder stores each enabled slot's final-normalized hidden span before output-row selection.
A model-specific capture already produced by the hidden pass takes precedence over the generic
final-normalized capture.

### Model-defined SWA rings

Model cache constructors use an independent sink-free ring for each SWA KV slot in Gemma 4,
Muse Glimmer, and Inkling 2 (including the looped model's logical slots). Global KV slots retain
full history. Gemma 4 shared layers read the donor's slot. For window width `W > 0`, ring capacity
is `R = align_up(W + max(prefill_chunk.unwrap_or(0), 1024), 64)`. Position `j` maps to `j % R`.
The causal mask still admits only `j <= p` and `p - j < W`, with the original model positions.

A normal append accepts at most `R - W + 1` rows. Model forward takes the minimum of that bound
across SWA slots and any configured prefill chunk. Gemma 4 can keep an oversized image span
whole by computing attention with temporary K/V and committing only the surviving ring suffix.
Exact dense attention gathers in logical order starting on a 256-row boundary. The gather fills
evicted positions within that aligned interval with masked `+0.0` K/V rows. The 0-ULP comparison
against a full-history Exact scan assumes finite evicted K/V and non-overflowing masked-score
arithmetic. The full-history reference computes `Q·K` before adding the mask and accumulates
`P·V` over every softmax entry, so a masked NaN, infinity, or overflowing score can change that
result even when the position is outside the window. Wrapped T2 Flash uses the cache layout directly.
Eligible T1 flash and Inkling 2 rel-sink kernels read wrapped physical rows with logical mask positions.
[Exact Inkling 2 attention](../FP_CONTRACT_INKLING2.md#2-per-head-l2_clip-log-scale-tau-relative-position-bias-and-dynamic-sinks)
keeps 32-key logical PV tiles across the physical seam.

The cache tracks the highest written endpoint across speculative rollback. For a positive rewind
to an earlier length `L` without a ring snapshot, the next query's window must begin at or after
the oldest retained row. Rewind is refused if
`(L + 1).saturating_sub(W) < ring_end.saturating_sub(R)`, where `ring_end` is the maximum of the
current length and the saved high-water mark. Atomic chunked forward preserves overwritten retained
rows for rollback, including the spare history in these model rings. For single-chunk hybrid
`atomic_call` checkpoints (`checkpoint_chunk_with(t, true)`), unquantised GPU model-defined
`SwaRing` slots without a user KV window or shared trunk and with donatable K/V stores
(`donatable(1, 1)`) stage overwritten rows via host UMA (`try_host_snapshot_swa`) into one pooled
GPU `Array` when total saved bytes are at most `HOST_SNAPSHOT_MAX_BYTES` (`64 KiB`), falling back
to the graph slice-and-concatenate path otherwise. See
[v1 persistence](../SERVE_PERSISTENCE.md#file-format-and-fingerprint) for the saved geometry and
the legacy flat-cache reader.

#### Model-defined SWA memory estimates

For model-defined SWA slots with neither a user KV window nor non-sealed KV quantization
(under sealed KV, SWA slots stay lossless 16-bit and use this same ring estimate while global
slots use `tq4::sealed::estimate`),
the runtime estimator follows the normal backing growth schedule up to ring
capacity `R`. Global slots use their full-cache estimate. Gemma 4 counts
only the donor slots using the separate local and global dimensions.

For `KvUse::MultiTurn` with a configured chunk size `C`, the estimator
adds rollback memory when a later call of at least `C + 1` tokens can start
at or after `max(prompt, 1)` within `context`. The CPU charges the estimated
SWA backing. The GPU chooses a start `s` by clamping `R` between
`max(prompt, 1)` and `context - (C + 1)`, then bills
`min(s, R, context - max(s, R))` copied rows. If any rows are copied,
it adds `ceil(copied_rows / C) + 1` pages per SWA layer.
For Inkling 2 on GPU in `KvUse::MultiTurn` with neither a user KV window nor KV quantization,
the estimator also ensures `checkpoint_bytes` (and `peak_bytes`) is at least one chunk of SWA
rollback storage: `n = min(R, effective_forward_chunk, context.saturating_sub(prompt.max(R)))`
rows (with `effective_forward_chunk = min(prefill_chunk, R - W + 1)` or `R - W + 1` when
unchunked), billed as `swa_layers * alloc::bucket(2 * num_kv_heads * head_dim * store_dt.size() * n)`.
[Ring estimate](../../crates/rustymetal/src/linear/hybrid.rs) ·
[Checkpoint snapshots](../../crates/rustymetal/src/kvcache/checkpoint.rs) ·
[Gemma 4 donor estimate](../../crates/rustymetal/src/gemma4/kv_estimate.rs)

### KV memory preflight

In the generic KV estimate, the per-token K and V plane row-byte sums and the TQ4 growth
estimate's per-side plane row-byte sums saturate at `usize::MAX`. The Metal preflight adds
weight bytes and estimated peak KV bytes in `u128` and returns `Error::Unsupported` if the
sum exceeds its limit. The limit is 90% of the recommended working set, reduced to 90% of
physical memory when that value is available and lower. [Estimator](../../crates/rustymetal/src/kvcache/estimate.rs)

### Window-mode visible keys

**Visible set and logical order (window mode).** `V(p) = {j ≤ p : j < S} ∪ {j ≤ p : p - j < W}`. A position
that is both a sink and in the window is counted once. So:
- `|V(p)| ≤ S + W`; while `p < S + W`, `V(p) = {0 ..= p}`, exactly the full model's visible set;
- with `s_vis = min(S, p + 1)` and `w0 = max(S, p + 1 - W)` (taking `p + 1 - W` as 0 when W > p + 1),
  `V(p) = [0, s_vis) ∪ [w0, p]`, the second range empty when `w0 > p`;
- the **logical key order** is ascending position, which is "sinks first, then window keys in position order"
  (every sink position is below every non-sink window position).

**Window-mode attention (the definition).** For query p, with the "Attention" definitions of a score and a
probability:
- `s_j = R(R(R(dot_chain_d(q, k_j)) * R(scale)) + 0)` for `j ∈ V(p)`: the masked-mode score sequence, with
  the `+0` of a visible mask entry (so a score of -0 becomes +0, as in the full model).
- `m` = max over V(p) (flushed selection, as softmax). `sum` = the fixed reduction tree with **key position j in
  tree slot j**: thread `j mod 256` adds the terms `exp_f32(s_j - m)` of its positions in ascending j, then the
  butterflies. This is the tree the full model's masked softmax builds over positions `0 ..= p`, where every
  invisible key adds `exp(-inf - m) = +0` to a non-negative partial (an exact identity); those terms are
  therefore skipped, not computed.
- `p_j = R(div(exp_f32(s_j - m), sum))` for `j ∈ V(p)`.
- `o_d = dot_chain` over `j ∈ V(p)` **in logical order**, from +0, stored once. Invisible keys take no step
  (their values may have been evicted).

Relation to the full model's masked `attention` (the existing `AttnMask` window mode) over the same keys:
- **Decode rows with S = 0 are identical**: for query p over keys `0 ..= p` with `Causal { offset: p, window: W }`,
  the masked full computation has the same scores, max, tree partials (invisible terms are exact +0
  additions), probabilities, and its P·V chain has extra *leading* steps `fma(+0, v_j, +0) = +0`, provided the
  evicted v_j are finite. So the window cache equals the full cache plus a window mask, bit for bit.
- With sinks, the full model's chain would have steps for the keys between the sinks and the window:
  `fma(+0, v, acc)` is `acc` unless `acc = -0` (an FTZ underflow) and v has a clear sign bit, when it is +0.
  Multi-row (prefill) rows of the full model also take *trailing* steps for keys after p (the causal-skip
  correction exists for exactly this). In both cases the only possible difference is the sign of an exactly
  zero output element reached through FTZ.
- Hence with `W ≥ offset + T` and S = 0 the window mode equals the full mode: decode rows bit for bit, prefill
  rows up to that zero-sign corner.

**Physical layout (window mode).** Per layer, K and V are buffers of `S + R` rows, `R = W + C`, C = the most tokens
one forward call writes (`prefill_chunk`, default 512 in window mode). Position j is stored at row j if j < S,
else at row `S + (j - S) mod R`. The buffer grows by doubling from 256 rows up to `S + R`; below that the map is
the identity. (Full mode grows the same way: doubling from 256 rows up to 4096, then by 4096 rows, so a growth step copies at most the cache once per 4096 tokens; capacity never changes a stored value or a result bit.) A call appending positions `P0 .. P0 + T - 1` (T ≤ C) overwrites positions `j - R`, all below
`P0 - W + 1`, the oldest key its first query still sees, because `R ≥ W + T - 1`. So memory is bounded by
`S + W + C` rows per layer for any context length, and evicted rows are reused. The kernels read keys through
this map in logical order (sinks, then the window keys as at most two contiguous ring runs); the map moves bits
only, so the physical layout never changes a result. Forward calls longer than C are split into chunks of C.
The KV-attention op takes any `(S, W, R)` layout but refuses a call of T > 1 query rows unless `R ≥ W + T - 1`
(with a smaller ring the call's own writes would evict keys its first rows see). A grown buffer is written
once: the old rows, the new rows and zero padding as one concatenation (bit copies).

**No-hole ring & capacity shrinking (`KvCache::shrink_to_fit` / `shrink_to`).**
- **Single-sequence ring has no holes:** restricted to the live positions `0 .. min(len, S)` (sinks) together with
  `max(S, len - R) .. len` (the live ring window), the map `j → row(j)` is injective and covers every storage row
  `0 .. min(len, S + R)` with no unused row below that bound. Eviction does not leave a hole: it is the next write's
  slot.
- **Shrink contract:** a shrink (`shrink_to_fit` / `shrink_to`) applies only to standard per-attention-layer K/V
  stores (`KvCache::layers`; MLA latent caches `mla_kv`, legacy TQ4, sealed KV caches, and DeepSeek-V4.1 caches fail closed with `Error::Unsupported`) and is pure bit
  movement of the stored rows `0 .. result_rows` of each populated layer, with `keep = len` in full mode,
  `keep = min(len, S + R)` in window mode, and `result rows = min(max(rows, keep), layer capacity)`
  (`shrink_to_fit()` passes `rows = 0`; any headroom rows `keep .. result_rows` are copied unchanged and never
  observed by a forward before being overwritten). Bit-carrier `take_rows` (`b16`/`b32` raw indexed copy) preserves
  all raw bit patterns verbatim (quiet/signaling NaN payloads, `±0`, subnormals, `±inf`, and packed `U32` quantised
  words), so every later forward on a shrunk cache gives the exact same bits as on the unshrunk cache and GPU == CPU
  holds by construction. Positions, layout `(S, W, R)`, length, linear-attention states, Qwen4 QSA/MTP stores, and
  Inkling2 conv stores are unchanged.

**Schedules (window mode; any schedule must give the bits above).**
- Single query row (decode): three stages as the "Attention" decode schedule, reading keys through the map:
  scores per (key, row), the softmax with position tree slots, P·V chains over the visible keys as at most
  three contiguous storage runs (sinks, ring up to its end, ring from its start). Scratch bound: rows in passes
  under the decode cap ([FP_CONTRACT_ATTENTION_SCRATCH.md](../FP_CONTRACT_ATTENTION_SCRATCH.md)).
- Several query rows (prefill chunks): the call's key range (the sinks, then the first row's window start to
  the last position) is gathered dense (bit copies; dequantised for a quantised cache, which is its
  definition). The dot products are one `matmul` (each output is exactly `R(dot_chain_d)`); a softmax kernel
  applies the score roundings, the max, the position-slot tree and the division per row over that row's
  visible columns and writes +0 at every other column; P·V is one `matmul` over all gathered columns. Its
  extra steps `fma(+0, v, acc)` for a row's invisible columns are identities except that they turn an
  accumulator of -0 into +0 (v with a clear sign bit) and that `0 · inf` is NaN; so a matmul output can
  differ from the definition only when it is a zero or a NaN, and exactly those elements are recomputed as
  the chain over the visible columns (`kv_pv_fix`). The query rows run in blocks whose scores fit a scratch
  budget (128 MiB), each block exactly the rows above over the same gathered columns: rows are independent, so
  the blocking never changes a bit. A quantised cache dequantises only the gathered range.

**Quantised cache.** On write, each (token, KV head) row of D values is quantised in groups of G values
(G divides D; G = 64 is the default and the CLI's, 32 is allowed) with `bits = 8` (4 is an experiment, not a
supported mode). Per group, exactly `reference::quant::quantize`:
- values flushed; `lo` = min, `hi` = max as selections in the order `-0 < +0` (no arithmetic);
- `range = sub(hi, lo)`; `scale = range > 0 ? div(range, 2^bits - 1) : 1`; `s = R(scale)`, `b = R(lo)`;
- `q = clamp(rint(div(sub(v, b), s)), 0, 2^bits - 1)`, a NaN quotient giving 0;
- non-finite: if the group holds a NaN or ±inf, or `range`, `s` or `b` is not finite, then `s = b =` the canonical
  NaN of dt and every `q = 0`, so the group dequantises to NaN (the host `quantize` rejects such input instead).

Packed row (U32 words): `D·bits/32` value words (value k of a word at bits `[k·bits, (k+1)·bits)`, MLX's
packing), then per group the parameters: for f16/bf16 one word `s_bits | b_bits << 16`, for f32 two words `s`,
`b`. For D = 128, G = 64, 8-bit, bf16: 34 words = 136 bytes instead of 256.

Dequantised value `x̂ = R(fma(s, q, b))` (the "Quantised matmul" dequantisation). **Attention is defined over
the dequantised cache**: every attention row is the row the unquantised mode computes with every cached K and V
row, the current call's own rows included, replaced by its dequantised copy. Kernels read the packed rows and
dequantise in registers; the result is the same bits. In full mode, single-query calls run the KV-cache kernels
(for one query at the last position they compute exactly `attention`'s decode row: no trailing keys), and
multi-row calls dequantise rows `0 .. offset + T` to a dense temporary and run `attention` unchanged (every
row is visible to the call; `kvcache::estimate` counts `ceil(512 MiB / layer) + 1` layers' dense
K, V: each lives until eval's next flush).

**Context shift (`KvCache::shift_context`, `serve --context-shift`).** `shift_context(model, n_keep, n_discard)`
drops cached positions `n_keep .. n_keep + n_discard`, moves the rest down, and re-rotates their keys by
`-n_discard` positions (`R(p - d) = R(-d) R(p)`); refused for recurrent/hybrid state, MLA, DeepSeek-V4.1, per-layer/model-wide
windows, Qwen4 QSA, dynamic NTK, position-dependent temperature, and quantised (including legacy TQ4 and sealed KV) caches
(`context_shift_unsupported`). When the shifted tail is empty (`n_keep + n_discard == len`), the layer is
truncated to its kept head slice without calling `rerotate_keys` (kept head keys stay bit-identical; `n_keep == 0`
clears the layer); when `len == n_discard` the reserve is reset to `0` (`kvcache/shift.rs`). Live `shift_context`
and `write_state` also fail closed when the cache holds media rows (`has_media_rows()`: M-RoPE `mm_pos` or 1-D RoPE
image/audio rows tracked via `first_media_pos: Option<usize>`). Under `serve --context-shift`, media requests cap
`max_new` at `ctx_size - prompt_len` and `shift_full_slots` skips media slots silently, keeping unshifted media
prefill/decode `0-ULP` identical to `--context-shift` off under `ExecMode::Exact`; rewinding to `len <= first_media_pos`
clears `first_media_pos` in `O(1)` (`mm_trim`) and restores text-only shiftability.

**Chunked prefill.** A model-defined SWA ring can split a forward call at its intrinsic chunk cap
even when no prefill chunk is configured. For the `Exact` schedules described above, with the
stated finite-history conditions, the row-by-row comparison with one call over the prompt is:
- Window and quantised-window schedules give bit-identical results. Each query uses its own visible set.
- Full and quantised-full schedules agree up to the signed-zero corner above. A row from the full
  prompt can take trailing masked steps that the last row of a chunk skips.

In `Fast`, changing the query count and occupancy can change the reduction schedule among
multi-query split-K, single-query-per-group split-K, and prefill. The Gemma 4 and Inkling 2
wrap fixtures bound the maximum absolute difference from the unwrapped fixture to 3% of its peak
absolute value. The Muse Glimmer fixture uses 5%. These comparisons require finite values.
The bidirectional-window fixture checks 0-ULP repeatability for the same T1 dispatch.
[Fast attention tests](attention.md#fast-flash-prefill-at-d--72)

If a multi-chunk call fails, the cache restores its prior length and every row still visible
from it. In window mode each chunk first copies the visible ring rows it will overwrite,
at most `W - 1` per layer per call. For a one-chunk call the caller evaluates the returned rows.

**Turn-boundary host-blob rewind ring (`kvcache::rewind`, `serve::radix::ring`).**
[`kvcache::rewind`] captures turn-boundary and pinned-prefix checkpoints for caches with recurrent
state or model-defined SWA rings (DeepSeek-V4.1 caches are refused in Slice 1: `capture_turn_checkpoint` returns `Error::Unsupported`, and `restore_checkpoint_into_cache` rejects atomically with `RestoreRejectReason::PartialLayerOrShapeMismatch`). Capture and restoration require `config.window.is_none()`.
Checkpoints use pageable host `Box<[u8]>` buffers (`0 B` wired Metal RAM for inactive entries).
Serve's [automatic turn checkpoints](../SERVE_REFERENCE.md#kv-persistence--context-management)
require recurrent state.
- **Captured fields:** per-layer `LinearState` (`conv`, `s`, including NemoChonk GDP-3 recurrent
  state), `qwen4_ple_conv`, `qwen4_prev_tokens`, `inkling2_conv`, `mm_pos`, and optional single-token
  `mtp_last_hc` (`<= 32 KiB`, `MTP_LAST_HC_MAX_BYTES`, admitting 3D `[1, 1, d]` with `d > 0` or 4D
  mHC `[1, 1, s, d]` with `s > 0 && d > 0`; `kvcache/rewind.rs`). `compute_arch_fingerprint` also
  folds NemoChonk GDP/DSA dimensions and per-block `is_gdp` schedule. Nonempty SWA slots also copy
  retained K/V rows into host blobs, starting at `max(len.saturating_sub(W), ring_end.saturating_sub(R))`.
  Restore checks both planes' dtype, shape, and matching row counts before rebuilding the ring.
  Checkpoints hold no live KV or MTP KV array handles. In-slot rewind reuses intact full-history rows and
  truncates `MtpState` in place to `token_len.saturating_sub(1)`.
- **Checkpoint selection.** `TurnRewindRing::best_rewind_match` considers the pinned anchor and recent
  turns. It checks `0 < token_len <= min(max_reuse, cache_len, prompt_tokens.len())` and
  `tokens.len() == token_len` before hashing the prompt prefix. Among hash matches it picks the
  longest checkpoint whose tokens are an exact prefix of both the cached tokens and the prompt.
- **Capture & restore:** capture runs `try_contiguous` + `crate::eval` + `st.buffer().to_vec::<u8>` into
  `Box<[u8]>`; restore validates `(slot_id, cache_gen, lora, arch_fingerprint, kv_quant_tag, layer_count,
  layer_mask, tensor (dtype, shape, bytes), token_len <= cache.len())` atomically before any mutation (`kv_quant_tag` encodes `SealedTq4 = 10`, `TqK4V2 = 11`, `TqK3V2 = 12`, `Auto = 13`, and sealed `restore_checkpoint_into_cache` rewinds tail visibility while rejecting positive targets before the sealed boundary via `RestoreRejectReason::CachePoisonedOrShorter`, wrapping `verify_prefix_stores_with_ring_restore` / internal `ERR_SEALED_REWIND`, whereas direct rewinds via `truncate_stateless` / `restore_prefix` surface `ERR_SEALED_REWIND`), allocates
  fresh pooled `Storage::alloc` + `s.write` + `Array::from_storage`, and clears `qwen4_last_res_hc = None` (also
  cleared by `truncate_stateless` and `restore_prefix`).
- **Schedule invariant & 0-ULP guarantee:** under `ExecMode::Exact` with matching post-boundary forward call
  segmentation, rewinding to a checkpoint and continuing produces **0-ULP (`to_bits()`)** identical logits and
  recurrent states to a fresh forward of the rewound prefix plus suffix (the full-mode prefill FTZ zero-sign
  corner above is an inter-schedule artefact, not a tolerance). Any metadata, shape, or budget violation fails
  closed without mutating the live cache (dropping oversized/failed snapshots or rejecting restore to a fresh
  prefill with HTTP 200).


### Paged KV pool

**Paged full-mode KV pool (`PagedKvPool` ↔ `reference::kvcache::paged_attention` ↔ `kv_paged_*` in `kvcache.metal`).**
In full unquantised mode, [`PagedKvPool::try_attention_layer`] / [`PagedKvPool::try_attention_layer_with_mode`] and
[`PagedKvPool::try_attention_layer_batch`] / [`PagedKvPool::try_attention_layer_batch_with_mode`]
(`Prim::KvAttentionPaged`) read keys and values through each sequence's physical block table in ascending logical
position order `j ∈ 0 .. min(offset + i + 1, seq_len)` (`phys = block_table[j / block_size]`, `in_blk = j % block_size`),
strictly bounding `j < seq_len` so stale tail rows `[seq_len, n_blocks * block_size)` are never read (Invariant I1).
The three stages (`kv_paged_scores`, `kv_paged_softmax`, `kv_paged_pv`) execute the identical score roundings,
position-slot softmax reduction tree, and sequential `fma` P·V chain as contiguous `Prim::KvAttention`
(`KvLayout::FULL`), inheriting its exact score/softmax/P·V formulas and `NaN`/`±Inf`/`±0`/subnormal special-value
rules: **0-ULP (`to_bits()`) GPU == CPU == contiguous `try_kv_attention`** across dtypes (`f32`, `f16`, `bf16`, and
16-bit KV stores under `f32` queries), permuted block IDs, CoW forks, and ragged batched decode (`B >= 1`).
That attention claim is full unquantised mode. Full-mode `Tq4` / `TqK8V4` is eligible for the pool
(`check_eligible` / `check_cache_eligible` / `for_model`, head dim via `reference::tq4::check_head_dim`);
this file does not claim paged TQ4 attention is 0-ULP against contiguous `try_kv_attention`.

**Batched write transaction & paged forward bridge (Slice 2A; `kvcache/pool/{batch,attend}.rs`, `nn/paged_forward.rs`):**
- [`PagedKvPool::begin_batch_append`] returns a multi-sequence RAII transaction (`PagedBatchWriteTx`, using
  borrowed `PagedSeqView` block tables and `SlotQkv` per-slot `(q, k, v)` inputs). It reserves CoW blocks
  (giving distinct copies to every slot sharing a partial tail block with `refcount >= 2`) and new tail blocks
  across all `B >= 1` sequences atomically under one allocator lock, chains per-layer writes linearly
  (`pool[l] -> copy_block* -> write(0) -> ... -> write(B-1) = p_final`), attends strictly against `p_final`
  via post-append views in `write_and_attend_layer` / `write_and_attend_pre_rope` (batching all `Tq == 1` slots into one paged attention call
  and dispatching `Tq > 1` slots individually, restoring slot order; sealed pools attend per slot through
  `SealedPool::write` / `SealedPool::attend`), checks in-place pool donation and
  evaluates all roots and pending pool planes in one `eval` in `commit_with_roots` before releasing superseded
  CoW blocks, and releases only newly allocated CoW/tail blocks on uncommitted drop.
- [`LlamaModel::forward_batch_tokens_paged`] drives `B >= 1` ragged sequences in one `[1, M_tot, hidden_size]`
  projection/MLP graph and one `eval` via `PagedBatchWriteTx`, returning `[m_s, vocab_size]` when
  `all_rows_per_slot[s]` is `true` or `[1, vocab_size]` (last row) when `false`. Eligible for
  `ArchId::Standard | ArchId::MiniCpm5 | ArchId::Qwen35Hybrid | ArchId::Lfm2` (plus dense unquantised
  paged KV on non-PLE, non-KV-sharing `ArchId::Gemma4`, text-only `ArchId::NemotronH` with full-causal
  NoPE attention, text-only `ArchId::MuseGlimmer` with at least one global NoPE layer and non-dynamic
  RoPE, and `ArchId::Llama4` with non-dynamic RoPE and at least one global NoPE layer when `C > 0`) with
  `sliding_window == None`, `layer_attn == None` (except non-PLE `Gemma4` and `MuseGlimmer`), no residual steering, and no multimodal
  projector, under `ExecMode::Exact` (GPU or CPU, `AttnImpl::Exact`, or `AttnImpl::Flash` with `D <= 512` and
  `C == 0` on `Llama4`)
  or `ExecMode::Fast` on GPU (dense, legacy `Tq4` / `TqK8V4`, or sealed `SealedTq4` / `TqK4V2` / `TqK3V2`
  with optional `dyadic_sparse` across `D ∈ {64, 80, 128, 256, 512}` on non-Gemma4/Nemotron-H/Muse-Glimmer/Llama4 models), preserving `q_norm`/`k_norm`,
  `output_gate`, `attn_temp_scale`, and active LoRA adapters (refused on LFM2 and Nemotron-H). `PagedPoolGeometry`
  (`pool/geom.rs`, derived from `KvModelTopology::from_model`) compacts `PagedKvPool` to `num_attn_layers`
  (`~75%` fewer pool layers on 3:1 hybrids), `N_glo` global layers (`~1/6` of layers on 5:1 `Gemma4`,
  `1/4` on 3:1 `MuseGlimmer`), or on `Llama4`, `N_glo = L / no_rope_layer_step` global NoPE layers under
  the chunked `C > 0` schedule (`1/4` of layers on 3:1 `Llama4`) or all `L` layers when `C == 0` (where
  `no_rope_layer_step == 0` and all layers retain RoPE and configured post-RoPE Q/K RMSNorm).
  [Hybrid recurrent paging](#hybrid-recurrent-paging) defines the per-sequence state commit and memory accounting.
  On `Llama4` (`llama4/paged_forward.rs`, `kvcache/pool/{geom_llama4,irope}.rs`,
  `serve/paged/estimate_llama4.rs`; see [FP_CONTRACT_LLAMA4.md §1.4](../FP_CONTRACT_LLAMA4.md#14-paged-kv-serve---paged-kv-forward_batch_tokens_paged)),
  dense unquantised global KV is admitted under `ExecMode::Exact` (CPU & GPU) and `ExecMode::Fast` (GPU), with
  `AttnImpl::Flash` allowed iff `C == 0` (`D <= 512`, refused when `C > 0`). Chunked local iRoPE layers (`C > 0`,
  `KvSpanKind::ChunkedIrope`) hold per-slot open chunks (`PagedSeq::irope`, `<= C` rows, `0 B` at `len % C == 0`)
  with Fast GPU batched decode (`try_fast_flash_decode_batch`, `ring = 0`) when no slot crosses or closes a seam,
  local mixed-store operands for `need <= C` and on Fast GPU T1 Flash (`use_t1`), and `store::widened` on `Exact` /
  non-T1 (`!use_t1`) for `need > C`. Under `ExecMode::Exact && AttnImpl::Exact`,
  single-token (`m_s == 1`) global slots use `Prim::KvAttentionPaged` while multi-token (`m_s > 1`) global
  slots lazily gather `[1, Hkv, need, D]` in store dtype (`write_and_attend_layer_exact_gather`, staging per-layer
  residual outputs via `commit_with_block_roots` whenever any slot in the batch has `m_s > 1`) and call
  `AttnImpl::Exact.attend` so masked-row `+Inf`/`NaN` FMA semantics match contiguous `LlamaModel::forward` at
  `0-ULP` under matched per-slot call segmentation; NoPE temperature scaling skips the multiply completely per
  slot when `off + m < attn_temp_floor_scale`. Header-only O(1) (`estimate_llama4_gguf_paged_bytes`) and
  loaded-model (`paged_raw_bytes_for_ctx`, `paged_resident_weight_bytes`) budgets share `irope_effective_rows` /
  `irope_chunk_layer_bytes_checked` (`(slots + radix)` open chunks) and `llama4_workspace_bytes_checked`
  (widening, multi-slot Exact global gather planes, and Exact score scratch). On the planned load path —
  standalone `precheck_llama4_paged` and router `estimate_model_bytes_for_router_budget` without
  `estimated_bytes_override` (explicit `estimated_bytes_override` returns `load_reserve: None` at
  `serve/loader/admission.rs:106-108`, whose loader fallback at `serve/loader.rs:301-308` recomputes KV without
  a cap override) — admission hands the KV reservation and effective cap to
  `Gguf::load_model_with_offload_and_kv_reserve` (`plan_gguf_moe_offload_meta`), yielding identical offload
  plans whenever planner inputs (including fixed-backbone accounting) match. Direct `PagedPoolGeometry::from_model`
  (`pool/geom.rs:171-189`) refuses every `Some(quant)` including `KvQuant::Auto`, non-empty single-sequence
  `begin_append` returns `"paged_kv: chunked iRoPE pool writes require forward_batch_tokens_paged"`, and a
  non-iRoPE pool returns
  `"forward_batch_tokens_paged: Llama 4 chunked iRoPE model requires a pool constructed via PagedKvPool::for_model"`.
  On non-PLE, non-KV-sharing `Gemma4` (`26B-A4B`, `31B`; `gemma4/paged_forward.rs`),
  only the global layers (`D = 512`, `W = 0`, `scale = 1.0`, storing distinct post-RoPE `K` and unit-norm `V`
  for dense `k_eq_v`) are pooled in `PagedKvPool`, while 5:1 sliding-window layers (`D = 256`, `W > 0`)
  live in per-sequence bounded dense rings (`PagedSeq::swa: Option<Vec<SwaRingSlot>>`, capacity
  `ring = paged_swa_ring_rows(W, prefill_chunk)` = `W + prefill_chunk` rounded up to a 64-row multiple,
  defaulting `prefill_chunk` to `1024` when unset or `0`, staged and committed atomically in
  `PagedBatchWriteTx` with the retained-ring rewind guard
  `prefix rewind target precedes retained SWA ring history` and exact-anchor-only
  radix forks). `Gemma4` PLE / KV-sharing models (`E2B`/`E4B`), 2-bit value quantisation on shared `K=V`
  global planes (`KvModelTopology::allows_v2b`), and quantised/sealed `Gemma4` paged global KV fail closed
  (both header-only pre-load via `validate_path_paged_kv_gemma4` and at load; `--kv-quant auto` resolves
  to dense on non-PLE `Gemma4`).
  On text-only `MuseGlimmer` (`general.architecture = "muse-glimmer"`; `muse/paged_forward.rs`,
  `serve/paged/muse.rs`), global NoPE full-causal layers (`!is_swa`) are pooled in `PagedKvPool`
  (`N_glo`) while interleaved-RoPE sliding-window layers (`is_swa`, `W > 0`) live in per-slot bounded
  dense rings (`PagedSeq::swa`, sized by `paged_swa_ring_rows(W, prefill_chunk)` and reusing
  `SwaBatchState`, `swa_append_raw`, `swa_attend_slot`, and `can_swa_fast_decode_batch` /
  `swa_attend_fast_decode_batch` via `FastFlashDecodeBatch` on Fast GPU when `2 <= B <= MAX_FLASH_DECODE_BATCH`,
  `head_dim ∈ {64, 128, 256, 512}`, and every slot span `m <= T1_DECODE_SPLITK_MAX_TQ`).
  The forward path preserves post-embedding parameterless RMSNorm, all three `attn_gate` forms
  (fused 4-output `qkv`, separate `ml.attn_gate`, and folded `None`), the separately `dt`-rounded
  `sigmoid_f32` pre-`o_proj` gate multiply, `muse::norm_pair`, and active LoRA adapters (`Q/K/V/O/AttnGate/Gate/Up/Down`),
  and refuses image tokens (`"Muse-Glimmer image tokens run in the single-sequence forward"`).
  For global NoPE layers, `MuseGlimmer` calls `PagedBatchWriteTx::write_and_attend_layer_exact_full_causal`
  (`pool/batch.rs`), which routes multi-row prefill slots (`m_s > 1`) under `ExecMode::Exact && AttnImpl::Exact`
  through `PagedKvPool::attend_dense_exact_causal_slot` (`pool/attend.rs`, gathering `[1, Hkv, view.len, D]`
  and calling `AttnImpl::Exact.attend` with `AttnMask::Causal { offset, window: 0 }`) so masked future
  non-finite `V` values propagate identically to contiguous `KvCache` (`0-ULP` on GPU and CPU), while
  single-row decode, `AttnImpl::Flash`, and `ExecMode::Fast` dispatch directly through `attend_planes_with_views`.
  Serving and CLI resolution before pool geometry (`validate_and_resolve_path_paged_kv_muse`,
  `precheck_loaded_muse_paged_kv`, `check_and_resolve_muse_paged_kv`, `resolve_kv_at_load_for_paged`)
  normalizes `--kv-quant auto` to dense (`None`); direct `PagedPoolGeometry::from_model` and
  `PagedKvPool::for_model` refuse every `Some(quant)` including `KvQuant::Auto` (`pool/geom.rs:201-214`,
  `pool.rs:280-310`). After header parsing (malformed GGUF geometry fails closed with
  `Error::Format("Muse-Glimmer paged KV geometry: ...")`) and generic pre-load embedding/flag checks on
  header-only validators (`validate_path_paged_kv_muse[_with]`, `validate_and_resolve_path_paged_kv_muse`),
  the Muse-specific rules (`check_muse_paged_kv_rules`) fail closed in locked precedence:
  dynamic RoPE (`"--paged-kv: dynamic RoPE is not supported for Muse-Glimmer or Llama 4"`),
  then all-SWA / zero global NoPE layers (`"--paged-kv: Muse-Glimmer requires at least one global NoPE layer"`),
  then explicit quantised, sealed, or sparse global KV (`"--paged-kv: Muse-Glimmer paged KV supports dense unquantised global KV only"`),
  followed by explicit Flash `head_dim` (`"paged_kv: --attn flash requires head_dim <= 512 (got {head_dim})"`)
  and normalized KV validation / `act_dt` compatibility checks (`--kv-dtype` vs `act_dt`, honoring `--f32-residual`).
  Checked header-only (`estimate_path_paged_kv_bytes_muse_checked`, O(1) on scalar/omitted
  `sliding_window_pattern`) and loaded-model admission (`PagedEngineState::new` calling
  `muse_paged_raw_bytes_checked` at `serve/paged.rs:99`, propagating the pinned overflow error
  `Error::InvalidArgument("--paged-kv: local KV memory budget overflows")`; whereas the scalar estimate
  wrapper `paged_raw_bytes_for_ctx` at `serve/paged.rs:169-185` maps estimator failure to `usize::MAX`)
  share `muse_paged_local_bytes_checked` (persistent `(slots + radix) * swa_ring_layer_bytes_checked`
  plus, when `slots > 0`, active SWA gather staging over `gather_tk = max(ring, (W - 1) + 255 + eff_chunk)`,
  optional `store_dt != act_dt` cast staging, and `attention_scratch_bound`) and
  `muse_paged_exact_global_workspace_bytes_checked` (charged only when `ExecMode::Exact && AttnImpl::Exact`
  and `n_glo > 0 && slots > 0`, `0` under `ExecMode::Fast` or `AttnImpl::Flash`: with
  `tk_blocks = 256 * max(1, ceil(ctx_size / 256))`, `tk_logical = max(1, ctx_size)`, and
  `tq = min(eff_chunk.max(1), tk_logical)`, two bucketed K/V store-staging pairs over `tk_blocks`,
  optional one K/V mixed-dtype cast pair over `tk_logical` when `store_dt != act_dt`, plus
  `attention_scratch_bound(heads, tq, tk_logical, act_dt.size(), usize::MAX)`), gating pre-load standalone
  (`precheck_muse_paged`, honoring `--mem-budget`) and pre-bind router preload
  (`precheck_router_muse_paged_preload`) admission before weight mapping.
  Dense `Exact` is **0-ULP (`to_bits()`) `GPU == CPU`** under both `AttnImpl::Exact` and `AttnImpl::Flash`.
  Against contiguous `forward` / `forward_batch_tokens_selected`, **0-ULP (`to_bits()`)**
  `GPU == CPU == contiguous` parity requires matched per-slot call segmentation (contiguous `forward` may
  split prompts on `cache.forward_chunk()`, whereas `forward_batch_tokens_paged` executes caller-supplied
  slot spans) under `AttnImpl::Flash`, and under `ExecMode::Exact && AttnImpl::Exact` additionally requires
  on SWA-bearing pools (`Gemma4`, `MuseGlimmer`) matching gathered SWA operands or finite masked SWA history
  where paged (`paged_swa_ring_rows`) and contiguous (`swa_ring_rows`) ring capacities differ
  (e.g. `W = 4, prefill_chunk = 60` gives a 64-row paged ring vs a 1088-row contiguous ring, where evicted
  masked rows are zero-filled in paged vs retained in contiguous so a masked `+Inf` in `V` can produce
  `0 * Inf -> NaN` in contiguous `AttnImpl::Exact` while remaining `0` in paged); `Tq4` / `TqK8V4` `Exact`
  is **0-ULP GPU == CPU**. On any error, `pool` and every
  `seq` stay rolled back to their pre-call logical state (`seq.len`, global block table, `seq.linear`,
  and the preserved old SWA rows `[(len + 1).saturating_sub(window)..len]` required by the next query
  at position `len` survive exact continuation). For SWA pools, an in-place donated wrapped write of up
  to the admitted maximum span `t = ring - window + 1` that faults mid-`eval` may overwrite evicted ring
  slots up to and including row `len - window` while leaving `[(len + 1).saturating_sub(window)..len]`
  bit-exact; rollback conservatively advances `swa_ring_highwater = max(swa_ring_highwater, start_pos + t)`,
  which can shrink older rewindable history per `(prefix_len + 1).saturating_sub(window) >= highwater.saturating_sub(ring)`
  while preserving exact `0-ULP` continuation from `seq.len`.
- `PagedKvPool::bucketed_bytes` and `PagedKvPool::estimate_bucketed_bytes(_for_model)` report the 16 KiB
  page-bucketed (`alloc::bucket`) backing pool bytes plus score scratch, TQ4 boundary-Q8 gather temporary
  allowance, and (for legacy `Tq4` / `TqK8V4` pools) the `128 MiB` (`KV_PREFILL_SCRATCH`) prefill scratch allowance.
  For sealed pools (`pool/attend.rs`), `bucketed_bytes()` reports `SealedPool::bytes()` (all packed K/V planes,
  sparse headers/sketches, RoPE/mask config arrays, and live `owned_bytes()` of refcounted sinks, active tails,
  and forests); `estimate_bucketed_bytes` reports `paged_sealed::seal_tx::estimate`, `estimate_bucketed_bytes_for_model`
  adds `sparse_pool_estimate` when `dyadic_sparse` is set, and `serve/paged.rs::paged_raw_bytes` /
  `estimate_path_paged_kv_bytes` separately reserve raw sinks, active tails, and sparse forests for
  `2 * slots + radix_cap` entries (`radix_cap` defaulting to `(slots * 6).clamp(6, 16)`).

**Serving scheduler integration (Slice 2B; `serve/paged.rs`, `serve/paged/{batch,radix,step}.rs`, `serve/config.rs`):**
- `rustymetal serve --paged-kv` (router key `paged_kv`, default `false`) allocates one upfront
  `PagedEngineState` sized to `slots.max(1) * ceil(ctx_size / 256)` legacy blocks, or
  `slots.max(1) * max(1, ceil(max(ctx_size - 16, 0) / 64))` sealed pages, validates the bucketed pool budget against usable unified memory
  (`check_paged_pool_budget`), and executes every prefill, ragged decode, and piggyback step strictly
  through `LlamaModel::forward_batch_tokens_paged` (zero silent contiguous fallback). `GET /props`
  reports `"paged_kv": bool`.
- `PagedRadixCache` stores CoW `PagedSeq` forks (`fork` / `fork_prefix`) keyed by `(tokens, lora)`
  (default cap `(slots * 6).clamp(6, 16)`) with late-binding before a slot's first prefill chunk
  (prefix reuse is disabled under Dynamic NTK RoPE).
- Before every step, 2-tier deterministic LRU reclamation (`ensure_free_blocks_for_step`) evicts
  `PagedRadixCache` entries by `(last_used, entry_id)` first, then idle paged slots holding blocks by
  `(last_used, slot.id)` via `seq.release()`. Prompts exceeding total pool capacity
  (using the active pool's block geometry) return HTTP `400`; unrecoverable step exhaustion under
  overcommit fails and resets only the offending slot with HTTP `503`, preserving sibling slots.
  Serving prechecks (`serve/paged/batch.rs:332-343`, `serve/paged/step.rs:292-302, 500-510`) emit
  `"{POOL_EXHAUSTED_PREFIX} (need {need} blocks, {free} free)"`, while `fail_paged_slot_error`
  (`serve/paged/step.rs:41-52`) classifies typed `Error::Unsupported(msg)` failures from
  `BlockAllocator::alloc` (`kvcache/pool_alloc.rs:80-85`), `PagedKvPool::begin_append`
  (`kvcache/pool.rs:514-518`), and `PagedKvPool::begin_batch_append` (`kvcache/pool/batch.rs:629-633`)
  via `is_pool_exhausted_error` (`kvcache/pool_alloc.rs:10, 17-19`, matching
  `POOL_EXHAUSTED_PREFIX = "PagedKvPool exhausted"`) before formatting `err.to_string()`
  (`"unsupported: PagedKvPool exhausted ..."`), mapping other `Error::Unsupported` payloads and
  non-`Unsupported` variants to HTTP `500`. `POST /slots/{id}?action=erase` is enabled without `--slot-save-path`;
  `aux_lane` requests share idle foreground paged slots; `excise` reasoning rewind capture is skipped
  on paged slots; `/v1/rerank` answers HTTP `400` (`ERR_PAGED_RERANK`).

`gather_layer` returns `[1, Hkv, seq.len, D]` in `self.dtype`. A `U32` Q8 plane is `try_kv_dequantize`.
A `Tq4` plane is `try_kv_tq4_decode` then `try_kv_tq4_rotate(..., inverse = true)`.
`paged_tq4_gather_layer_unrotated_and_dtype_guards` (`kvcache/pool/tests.rs`) locks 0-ULP `to_bits` against
that decode-then-inverse-rotate definition (boundary layer 0 is Q8 when `tq4_protect_boundaries`). A
`max_diff < 0.25` check against the pre-quant tensor is only a smoke check that the result is in unrotated
space: it is not a numerical bound and not 0-ULP versus the pre-quant activation.

Eligibility & mode guards (`pool/geom.rs`, `pool.rs`, `pool/attend.rs`, `tq4/mod.rs`, `offload/cli/kv_load.rs`):
non-eligible recurrent models (`Qwen4`, `Inkling2`, `Glm5`, pure-Mamba Nemotron-H, `NemoChonk`, `DeepSeek41`, or
zero-attention pure-linear stacks) return `"paged_kv: model has recurrent state; paged KV is not supported"`.
Uniform full-causal GQA recurrent hybrids (`Qwen35Hybrid`, `Lfm2` / `Lfm2Moe`) are eligible via compacted
`PagedPoolGeometry` (`paged_layers = num_attn_layers`) and per-sequence `PagedSeq::linear` with exact-anchor
reuse only (`SlotKv::has_recurrent_state()` delegates to `PagedSeq::has_recurrent_state()`, preventing
`TruncateStateless`; `PagedSeq::reusable_prefix(n)` returns `n` only for `n == self.len`, else `0`;
intermediate `truncate`/`fork_prefix` with `0 < n < len` fail closed with
`"paged_kv: cannot truncate recurrent PagedSeq to intermediate prefix"` /
`"paged_kv: cannot fork recurrent PagedSeq to intermediate prefix"`). `Llama4` GGUF models are eligible in
dense unquantised global KV mode (`--kv-quant auto` resolves to dense `None`; explicit non-dense `--kv-quant`
and `dyadic_sparse` return `"--paged-kv: Llama 4 paged KV supports dense unquantised global KV only"`;
chunked `C > 0` with `AttnImpl::Flash` returns `"Llama 4 chunked iRoPE does not support AttnImpl::Flash"`;
`Scaling::Dynamic` returns `"--paged-kv: dynamic RoPE is not supported for Muse-Glimmer or Llama 4"`;
schedules with zero global NoPE layers return `"--paged-kv: Llama 4 requires at least one global NoPE layer"`;
rewinds past the open iRoPE chunk return `"prefix rewind target precedes retained Llama 4 iRoPE chunk"`, and
non-seam intermediate forks return `"paged_kv: cannot fork Llama 4 chunked iRoPE PagedSeq to non-chunk-boundary intermediate prefix"`). Paged sparse KV refuses dynamic RoPE
scaling (`"paged sparse KV does not support dynamic RoPE scaling"`, `pool.rs`, `paged_sealed/dyadic_state.rs`).
Windowed `Tq4` / `TqK8V4` / sealed KV returns `ERR_SWA_WINDOW_SHIFT`. Sealed KV under non-Fast or CPU
execution returns `ERR_MODE` (`"paged sealed KV requires Fast GPU execution"`). Affine quantisation, unresolved `Auto`,
a window, sinks, and remaining non-full models (uniform sliding window, other per-layer attention, gpt-oss,
DeepSeek2, Nanbeige, populated `mla_kv`) still return `"paged_kv: only full-mode non-quantised KV is supported"`
for legacy paging (while Gemma 4, Muse-Glimmer, and Llama 4 apply their dedicated dense-only / PLE / dynamic-RoPE /
global-NoPE / Flash-iRoPE guards above). `attend_planes_with_views` supports both `AttnImpl::Exact` and `AttnImpl::Flash`
(with `D <= 512`, else `"paged_kv: --attn flash requires head_dim <= 512 (got {d})"`) across
`ExecMode::Fast` on GPU (dense via `FastKvAttentionPaged` below, paged `Tq4`/`TqK8V4`/boundary-Q8 via the T1
paged path, and sealed KV via the Fast sealed path) and `ExecMode::Exact` (GPU or CPU, dense via
`Prim::KvAttentionPaged` for `Exact` or `Prim::FlashAttentionPaged` for `Flash` below, and legacy
`Tq4`/`TqK8V4` via `KvTq4AttentionPaged` or `T2FlashPrefillDecoded` for `Flash` with `Tq > 4` within `128 MiB`). `offload::cli::resolve_kv_at_load_for_paged`
with `paged_kv = true` accepts `{none, tq4, tq-k8v4, tq-k4v2, tq-k3v2}`. Fast GPU
`tq4` resolves to `SealedTq4`; Exact and CPU keep legacy `tq4`. The sealed presets and
`--kv-sparse-top-k` require Fast GPU. Legacy `tq4` and `tq-k8v4` honor `tq4_protect_boundaries`.
`serve/paged.rs::validate_paged_kv_config` (re-exported by `serve/config.rs`) and
`serve/paged.rs::validate_paged_kv_model` additionally refuse `--embeddings`, `--attn flash` when
`head_dim > 512` (`"paged_kv: --attn flash requires head_dim <= 512 (got {d})"`), `--low-mem`,
`--context-shift`, `--slot-save-path`, `--cache-disk`, speculative flags (`--draft-*`, `--spec-ngram`,
`--mtp > 0`, `--mtp-model`), `--mmproj`, residual steering, and bidirectional encoders;
`serve/profile.rs::apply_resolved_knobs` skips cached tune-profile `attn` overrides when `paged_kv` is enabled.

### Hybrid recurrent paging

`PagedPoolGeometry` maps each uniform full-global attention layer to a compact pool index and
requires at least one such layer. `PagedSeq::linear` keeps state at model-layer indices
(`GatedDeltaNet` on Qwen3.5 hybrids, `ShortConv` on LFM2 / LFM2-MoE, and `Mamba2` on
Nemotron-H / Nemotron-H-MoE). The forward pass reads each
sequence's committed state and stages its replacement with `PagedBatchWriteTx::set_linear_state`.
LFM2 and Nemotron-H retain the F32 residual stream used by contiguous execution. A nonempty append through `PagedKvPool::begin_append`
on a recurrent pool or sequence returns `"paged_kv: recurrent pool writes require forward_batch_tokens_paged"`.
`commit_with_roots` requires a staged state for every recurrent layer of each slot that appends
tokens. It evaluates the state arrays with the logits and KV writes before publishing the new state
and advancing the sequence length. Slots that append zero tokens keep their committed recurrent
state.

Serving budgets recurrent storage outside the compact pool in both `paged_raw_bytes` and
`estimate_path_paged_kv_bytes`. The recurrent term is `(slots + radix_cap) * per_slot_bytes`.
Let `bucket` round each allocation up to 16 KiB with a one-page minimum. The per-layer estimate
for one sequence is:

- Qwen3.5 Gated DeltaNet: `bucket(max(K − 1, 0) * (2 * Hk * Dk + Hv * Dv) * activation_bytes)
  + bucket(4 * Hv * Dv * (Dk + 1))`. The second allocation includes the F32 scan state and
  one output row.
- LFM2 ShortConv: `bucket(4 * max(K − 1, 0) * hidden_size) + bucket(4)` for the F32 convolution
  history and one F32 placeholder.

- Nemotron-H Mamba2: `bucket(4 * (K − 1) * C) + bucket(4 * H * P * N)`, where
  `C = H * P + 2 * G * N`. The checked header and live estimates also reserve one staged
  state set and the largest single-block scan workspace per active slot, using the effective prefill chunk.

Nemotron-H pages contain only uniform full-causal NoPE attention K/V. Its feed-forward blocks
are stateless and keep no KV or recurrent storage. Each slot's own span advances Mamba2.
The transaction copies the F32 state out of the packed scan output; single-token and small batched
1-token/slot decode (`counts <= 1` and `m_tot <= FAST_NORM_PAIR_MAX_ROWS = 16`) skip explicit
per-block materialization at commit (executing resident Fast decode in one eval flush, whereas
offloaded MoE layers still evaluate routing IDs and their input dependencies during forward before
the final commit eval), while multi-token prefill (`counts > 1`) or larger batches (`m_tot > 16`)
materialize block outputs (including any fused next-block norm input) before publishing the new
prefix, which requires all blocks and the logits to evaluate successfully.
A failed append leaves the previous prefix usable.

Nemotron-H supports dense unquantised storage in Exact (CPU or Metal) and Fast (Metal GPU)
execution with `--attn exact` or `--attn flash` (the latter fails closed above `D = 512`;
`--attn auto` resolves to `flash` on Fast GPU when `D <= 512` and `exact` above `D = 512`, as on
`Standard`/`LFM2`, with automatic T2 fallback `t1_attn_flash_paged_t2[_flash]_fallback` at the
selected attention implementation for head dimensions lacking a Fast paged kernel). Quantised,
sealed, or sparse KV return `"--paged-kv: Nemotron-H Mamba2 requires dense unquantised KV"`;
spilling and pure-Mamba (zero attention) models remain refused before pool allocation.
The Exact 0-ULP contract covers logits, logical K/V, and both Mamba2 states against contiguous
execution at the same attention implementation, dtype and per-slot chunk boundaries. Fast GPU
paged execution repeats at 0-ULP across identical device/shape/chunk schedules and page
permutations/CoW, and satisfies the dense Fast paged attention bounds below.

The GGUF header estimate uses parsed topology when available. The metadata fallback excludes
`nextn_predict_layers` from the body count. Qwen3.5 uses the Boolean `attention.recurrent_layers`
mask when long enough, otherwise it counts full layers with `body_layers / full_attention_interval`
(default 4, minimum 1). LFM2 can count attention layers from positive KV head-count array entries.
Scalar head-count metadata stays scalar, and the fallback counts periodic Qwen3.5 layers and
estimates pool bytes without a loop over the layer count.

### Fast sealed-page routing and moments

Fast GPU sealed paging keeps a lossless 16-row sink and starts its 64-row
pages at token 16. A page becomes packed at its last token. Earlier queries
in the same append see only the visible raw rows. The sink and active raw
tail are shared by reference. Appends to shared storage copy the raw page.
An exclusive append can write past the committed length in place. A radix match inside a
previously sealed page ends at that page's start and replays the remaining
tokens. Direct forks and truncations into previously sealed pages fail.
Dense paged/contiguous maximum absolute bounds are 1e-4 F32, 1e-3 F16 and
1e-2 BF16 queries. A page sketch projects the page's pre-RoPE key mean.
An 80-channel attention head uses 128-channel codec storage and returns
only its 80 activations. Its routing sketch still uses three words.

The Fast sealed-page router uses the same symmetric low-frequency RoPE mask
and routing-only Walsh transform as contiguous Wave 2C, including the
cross-tile butterfly over complete H64 tiles. An incomplete H64
channel tile uses zero-padded input and emits only its real channels.
Sketches have `ceil(D / 32)` words and zero high padding bits. Both signed
zeros set a bit, and non-finite transformed channels clear it. The router
scores each logical block through its physical page ID, using the maximum
agreement over the GQA group. It selects the greatest keys
`((D - popcount(q XOR page)) << 20) | (logical_block & 0xfffff)`,
preferring newer logical blocks on ties, then emits ascending logical IDs.
Scalar, NEON and Metal index parity requires zero mismatches. Query projection
parity is checked where the absolute Walsh component exceeds `1e-5`.

Each physical sparse-page header stores two F32 values per stored key
channel and KV head, the pre-RoPE key mean and M2. For YaRN, the query and key rotary channels
carry the attention factor before projection and moment accumulation. The paged dyadic forest
folds those headers together with sealed value means in ascending logical page
order. Each leaf has mass 64. A binary carry joins the older subtree on the
left with the newer subtree on the right, so at most 16 power-of-two nodes
remain. The mean position of each node is the midpoint of its logical token
interval. Selected pages use these same headers for subtraction from the
forest. The remaining mass is discrete, and non-negative residual M2 is
the F32 parallel Welford inverse with a zero clamp. The forest stores at most
65,535 complete pages. Sparse attention builds it on first use and extends a
valid prefix by binary carries. Sparse decode runs only with a nonempty raw
tail and more complete pages than `top_k`. The decode that seals a page uses
dense sealed attention. Split 0 accumulates sinks and tail before summaries.
Other splits consume complete pages. Exact rows plus remaining summary mass
equal the causal endpoint, with a maximum absolute downdate error below
1e-3 against the Welford reference.

Operators and guards (`array/prim.rs`, `kvcache/tq4/paged_sealed/{mod,ops,dyadic_state,seal_tx}.rs`,
`eval/{cpu,gpu,profile}.rs`, `grad.rs`, `domains.rs`, `spillcheck.rs`):
- **Primitives, shaders & profiler labels:** `Prim::PagedSealedAttention([u32; 17])` (profiler labels
  `"t1_tq4_paged_sealed_sparse"` when `params[11] != 0`, else `"t1_tq4_paged_sealed_attend"`),
  `Prim::PagedDyadicHeader`, `Prim::PagedDyadicSign`, and `Prim::PagedDyadicFold { start_block }`
  dispatch to `paged_dyadic_route_t1.metal` and `flash_decode_paged_sealed_tq4_t1.metal` in
  `Domain::SealedTq4Fast` (51 pipelines: 15 `t1_tq4_paged_dyadic_sign_d{64,80,128,256,512}_{f32,f16,bf16}`,
  4 `t1_tq4_paged_dyadic_{score,route,fold,header}`, and 32
  `t1_tq4_paged_sealed_{attend,sparse}_d{64,128,256,512}_{f16,bf16,f32_kvf16,f32_kvbf16}`), reusing
  `t1_tq4_sealed_merge_d{64,128,256,512}_{f16,bf16,f32}` when `splits > 1`. All 51 pipelines are audited
  by `spillcheck` (and standalone `spillcheck --paged-sealed`) for `0` register spills and
  `staticThreadgroupMemoryLength <= 16 KiB`.
- **Fail-closed guards:** `PagedKvPool::new_with_config` requires `Device::Gpu`, `Dtype::{F16, BF16}`,
  `block_size == 64`, and `head_dim ∈ {64, 80, 128, 256, 512}`. All four primitives refuse CPU evaluation
  with `ERR_MODE` (`"paged sealed KV requires Fast GPU execution"`) and autograd with
  `"autodiff requires ExecMode::Exact (T2)"`. `ops::attend` validates finite non-negative `scale`,
  `check_t1_logical_endpoint` (`u32::MAX - 1024`), threadgroup limits, and routing/split scratch against
  `ctx.max_buffer_length`; `SealedPool::write` refuses `new_pages > 65,535`
  (`"paged sealed KV exceeds 16 dyadic levels"`). Direct legacy pool APIs (`begin_append`,
  `try_attention_layer_batch_with_mode`, `k_plane`/`v_plane`, `gather_layer_planes`) refuse sealed pools
  in favor of `PagedBatchWriteTx`, and `validate_paged_kv_config` / `resolve_kv_at_load_for_paged` refuse
  explicit `--[no-]kv-tq4-protect-boundaries` on effective sealed paged modes.

### Tiered sealed-page spilling, Lagrangian dual LRU & V4-to-V2 down-tiering

Opt-in serving KV page spilling (`--kv-spill-dir DIR`, `--kv-gpu-pages N` default `64` when
`--kv-spill-dir` is given without `--kv-gpu-pages`, `--kv-spill-kappa K` default `2`,
`--[no-]spill-deterministic` default `true`, `--[no-]kv-spill-transcode-v2b` default `true`; router JSON keys
`kv_spill_dir`, `kv_gpu_pages`, `kv_spill_kappa`, `spill_deterministic`, `kv_spill_transcode_v2b`) requires
`--paged-kv` with Fast GPU sealed KV (`tq4`, `tq-k4v2`, or `tq-k3v2`) and at least one of `--kv-spill-dir` or
`--kv-gpu-pages`; orphan modifiers or invalid/`0`/empty values fail closed (exit `2` in CLI,
`Error::InvalidArgument` in router config).

- **Pinned metadata vs. tiered per-layer payloads:** Physical-page 1-bit symmetric-`Pi_B` sign sketches,
  pre-RoPE page moment headers `moment_hdr`, per-sequence `<= 16`-node dyadic Welford forests, and
  sink/active-tail pages remain permanently GPU-pinned (`< 0.4%` of KV bytes). Individual
  `(global_layer_idx, page_id)` sealed 64-token payload pages tier between wired GPU `PagedKvPool` and
  unwired host memory / `1 MiB`-aligned `F_NOCACHE` NVMe slabs (`MAX_OPEN_SLAB_FDS = 32` bounded open
  slab descriptors, drained and unlinked on graceful CLI interrupt shutdown via `with_interrupt_shutdown` /
  `serve_spilling_router`) tagged with `(page_id, generation_u32, v_width: u8)`
  (`kvcache/tq4/paged_sealed/lru_dual.rs`, `serve/spill_arena.rs`, `examples/serve/cli.rs`).
  Sealed-page GPU extract/upload transfers batch across evicted/faulted pages (`extract_pages` /
  `upload_pages` in `kvcache/tq4/paged_sealed/seal_tx.rs`), and per-slot GPU routing buffers are
  recycled in place once exclusive (`SpillRouteScratch` in `serve/paged/spill.rs`).
  Freeing or recycling a page increments its allocator `generation_u32` and invalidates all spilled entries
  for that `page_id`, rejecting any stale or aborted in-flight COW prefetch read. One shared `PagePinTable`
  spans all slots in `PagedSpillRuntime` so COW-forked slots cannot evict each other's pinned pages.
- **Zero-re-rotation `SealedTq4` (`72*D B`) $\to$ `TqK4V2` (`56*D B`) down-tiering (`transcode_v4_to_v2`):**
  Gated strictly on `!is_keqv_shared && v_width == CodeWidth::Four` and `--kv-spill-transcode-v2b` (passing
  shared `k_eq_v` planes such as Gemma-4 and non-`Four` pages through unchanged; validating
  `v_qs.len() == v_meta.len() * QS_WORDS_PER_BLOCK`). For each 64-element V block:
  - `+0.0` (`0x0000`) and `-0.0` (`0x8000`) canonicalize to `sigma2 = 0x0000` with zero codes `[0; 4]`;
    non-finite `sigma4` (`±Inf`, `NaN`) canonicalizes to `CANONICAL_NAN_F16` (`0x7e00`) with `[0; 4]`.
  - Normal blocks re-quantize already-rotated `V` residuals `4b -> 2b` using `T2[0] = 0x3df9_de36` and
    `C2_POS = [0x3d67_7c23, 0x3e3f_ff2d]`, accumulating `num` and `den` in sequential `i = 0..64` left-fold
    order via `reference::ops::{add, mul}` (`num = add(num, mul(c4, c2))`, `den = add(den, mul(c2, c2))`),
    then computing `sigma2 = f32_to_f16(mul(s4, div(num, den)))`.
  - If `f16_to_f32(sigma2)` overflows to non-finite (`±Inf`/`NaN`), output `CANONICAL_NAN_F16` + `[0; 4]`;
    if it underflows to `±0.0`, output `0x0000` + `[0; 4]`.
  - Zero `H_64` re-rotation, zero `v_mean` reads, `0-ULP` K-plane / K-logit parity, and exact
    `72*D -> 56*D` bytes/head-page (`-22.22%` total, `-44.44%` V plane). Faulted-in cold pages scatter dense
    4-word `v2_qs` into words `0..4` of each 8-word `p.vb = 4` GPU `vq` cell, set bit 0 (`PAGE_FLAG_V_WIDTH_2B`)
    in per-layer `page_flags[page_id]`, and decode natively as `TqK4V2` via `t1_seal_codes(..., 2u)`.
    Re-sealing a recycled physical page resets `page_flags[pid]` to `u32::from(widths[1] == CodeWidth::Two)`.
- **Scale-free Lagrangian dual LRU (`LayerDualLru` / `SeqDualLru`):** Normalizes raw Hamming distances across
  `head_dim in {64, 80, 128, 256, 512}` as
  `z_{t,l}(b) = max_{g in G_h} precise::divide(float(d_eff - 2 * popcnt(q_bits ^ s_p)), precise::sqrt(float(d_eff)))`,
  scores `score_{t,l}(b) = fma(1.0, z_{t,l}(b), lambda_{t,l} * 1[page(b) in R_{t,l}])` with
  `lambda_{t,l} = beta + pi_{t,l}` (`beta = 0.15`, `eta = 0.25`, `pi_max = 3.5` (`PI_MAX = 3.5`),
  `DELTA_PI_MAX = 2.0`, `max_safe_lambda(dim) = mul(0.5, sqrt(dim as f32))` so
  `lambda_max = 3.65 < 4.00 = max_safe_lambda(64) <= max_safe_lambda(D)` across all supported head dims),
  packs `route_score_key(score, logical) = (qsc << 16) | (logical & 0xffff)` where
  `qsc = clamp(rint(fma(1.0, score, 24.0) * 512.0), 0, 65535)` (`blocks <= 65536`, ties broken by larger
  logical index). The routing telemetry retains the uncapped physical cold-fault union
  `M_union = |B_{t,l} \ R_{t,l}|`. For nonempty routes, the controller feeds only the capped
  admitted cold count `M_admitted = cold_faults.len()` into `next_pi`, updating `pi` via
  `reference::ops::{add, sub, mul}` (each primitive rounding separately, nearest-even with signed
  DAZ/FTZ, preserving `max`/`clamp` comparison and signed-zero behavior) in exact binary32 order
  identically across `select_step`, `select_step_multihead`, and `decision_from_gpu`:
  `raw_delta = mul(eta, sub(M_admitted as f32, kappa as f32))`,
  `cap = max(mul(eta, kappa as f32), DELTA_PI_MAX)`,
  `pi_{t+1,l} = clamp(add(pi_{t,l}, clamp(raw_delta, -cap, cap)), +0.0f32, pi_max)`,
  `lambda_used = add(beta, pi_{t,l})`.
  A fresh layer starts at `pi_init = +0.0` (`DEFAULT_PI_INIT`, binary32 `0x0000_0000`).
  The default `lambda_0 = reference::ops::add(beta, pi_init)` is binary32 `0x3e19_999a`.
  `reset_pi()` restores the stored `pi_init`.
  `try_with_pi_init` sets both the current price and the reset
  price, accepting only finite values in `[0, pi_max]`. Invalid values return `Error::InvalidArgument`
  with `dual LRU: pi_init must be finite and in [0, pi_max]`.
  `paged_dyadic_route_t1.metal` accepts optional `residency_bitmap`, `lambda_per_layer`, runs a 32-bit
  threshold search (`1u << 31u`) when LRU scoring is enabled vs 30-bit (`1u << 29u`) when off, filters
  deferred cold candidates `P_{t,l}` by `z(b) >= min_{r in B_{t,l} cap R_{t,l}} z(r)` via a 26-bit
  threshold search (`1u << 25u`), and emits up to `kappa` packed `def_out[at] = rk = ((dim - best + 1u) << 16u) | (logical & 0xffffu)`
  entries per head (bit 31 = `0`, `<= 0x0201_ffffu`, sentinel `0xffffffffu` for empty slots; `0` register
  spills across all 51 paged sealed/dyadic PSOs; default-off stays at 30 threshold passes and
  `page_flags_on = 0`). Multi-head `decision_from_gpu(page_ids, hkv, selected_logical, deferred_packed) -> Result<DualStepDecision>`
  (called with `pool.hkv()` in `serve/paged/spill.rs`) and `select_step_multihead` fail closed with
  `Error::InvalidArgument` on `hkv == 0`, `page_ids.len() > 65536`, non-multiple `selected_logical` /
  `deferred_packed` lengths (`% hkv != 0`), empty `z_scores_per_head`, or `page_ids`/`z_scores` length
  mismatches (returning an empty decision with unchanged `next_pi = self.pi` when `page_ids`,
  `selected_logical`, or `k` is empty). Both deduplicate per-head votes before tracking parallel
  `selected_votes` head occurrence counts (saturating-adding votes and taking `max(logical)` across logical
  blocks aliasing a physical page). `R_{t,l}` denotes policy residence and `B_{t,l}` contains all
  selected attention pages. Rank cold pages by descending `(head_votes, max_logical)` and admit the
  first `A = min(gpu_pages, max(kappa, DEFAULT_COLD_ADMISSION_CAP))` as `cold_faults`, with
  `DEFAULT_COLD_ADMISSION_CAP = 5`. Attention uses the full selection, and the LRU retains every
  selected block's vote count. The full cold union is excluded from deferred candidates. At the
  default cap (`A = 5`) and controller settings (`kappa = 2`, `eta = 0.25`), the max raw positive
  delta is `0.75` (binary32 `0x3f40_0000`) per step.
  Capped routing requires full in-place sealed GPU backing. Every referenced page of the live
  generation retains valid K/V payloads and matching V-width flags through GPU completion.
  A reclaiming pool must materialize all selected pages before attention or refuse capped routing.
  Route building checks the backing capability before GPU encoding and returns
  `Error::Internal("capped KV spill admissions require full sealed GPU backing")` if absent.
  Decode valid `deferred_packed` entries
  (`e != u32::MAX`, bit 31 clear, `logical < blocks`) into `(logical = e & 0xffff, agree = e >> 16)`
  (deduplicating per head by `max(agree)`), aggregate `(max_agree, votes, logical)` across cold non-faulted
  blocks (equivalently `(max_z, votes, logical)` via `f32::total_cmp` in `select_step_multihead`), sort
  descending `Reverse((max_agree, votes, logical))`, and select up to
  `kappa.saturating_sub(cold_faults.len()).min(gpu_pages.saturating_sub(cold_faults.len()))` unique
  physical pages in descending priority order. Equivalently, the budget is
  `min(kappa, gpu_pages).saturating_sub(cold_faults.len())`. A selected cold-fault count at
  or above that minimum leaves zero deferred admissions. The total planned routed reads are at most
  `A`, and equal `max(min(M_union, A), min(kappa, gpu_pages))` when deferred candidates fill the budget.
  Only `M_admitted = cold_faults.len()` drives `next_pi` and ignores deferred prefetch,
  so the price can decrease when `M_admitted < kappa` even if deferred prefetch fills the remaining
  budget or `M_union > kappa`.
  For identical page mapping, residency bits, `pi`/config, sketches, head layout, step schedule, and
  `top_k`, CPU `select_step_multihead` matches actual Metal routing passed into `decision_from_gpu`
  exactly on ordered `selected`, `selected_votes`, `cold_faults`, `deferred_prefetch`, and `misses`,
  and at `0-ULP` (`to_bits()`) on `lambda_used` and `next_pi` across `D in {64, 80, 128, 256, 512}`,
  `H_kv in {1, 4, 8}`, and `pi in {0.0, 0.5, 1.75, 2.0, 3.5}` (including binding multi-head caps and
  deferred candidates).
- **`0-ULP` deterministic step-barrier prefetch & telemetry:** Under `--spill-deterministic` (default `true`),
  async host/NVMe prefetches for deferred candidates `\mathcal{P}_{t,l}` run on independent per-slot
  step streams (`dispatch_slot_prefetch` / `await_slot_step_barrier` / `cancel_slot_prefetch` in
  `serve/spill_arena.rs`, preserving the unscoped arena watermark and closing staging before shutdown
  joins the worker) and commit into
  `\mathcal{R}_{t+1,l} = LRU_C((\mathcal{R}_{t,l} \cap \mathcal{B}_{t,l}) \cup (\text{admitted_cold} \cap \text{committed}) \cup (\mathcal{P}_{t,l} \cap \text{committed}))`
  strictly at the step `t -> t+1` barrier before `evict_excess()` in deterministic touch order:
  (1) resident `\mathcal{R}_{t,l} \cap \mathcal{B}_{t,l}` ascending by `(sel_votes, prior_lru_pos)`,
  (2) committed `cold_faults` ascending by `(sel_votes, logical)`, and
  (3) committed `deferred_prefetch` last (MRU tail; `deferred_prefetch.iter().rev()` filtered by
  `committed_prefetch` in deterministic mode so rank-1 deferred sits at MRU and survives `evict_excess()`,
  and remaining `committed_prefetch` last in non-deterministic mode). `LRU_C` starts from the existing
  LRU order, so untouched residents remain eligible for eviction in that order. Page-ins count only
  successful generation-validated uploads. Skipping an upload preserves the existing GPU payload
  and V-width flag, including native V4 if the page has yet to be uploaded from its transcoded V2
  copy. Outstanding slot prefetch work
  retires when requests finish or cancel, when a cached sequence continues or truncates, and at
  prefill. This guarantees `0-ULP` bit-identical GPU
  attention outputs, `\pi_{t,l}`, and
  `\mathcal{R}_{t,l}` across `128` decode steps under injected `0..3 ms` read jitter. Under `C_gpu = 25%`
  of middle pages, per-step admitted cold faults and total planned routed reads respect the hard
  admission cap `A = min(gpu_pages, max(kappa, DEFAULT_COLD_ADMISSION_CAP))`, regulated steady-state
  admissions and planned routed reads satisfy `E[M_admitted] <= kappa + 0.15` and
  `E[cold_faults.len() + deferred_prefetch.len()] <= kappa + 0.15`, and uncapped union demand
  satisfies `E[M_union] <= kappa + 0.25`.
  Planned admissions can average above `kappa` even when the mean cold-fault count is at `kappa`.
  In the seeded Step-1 sweep across all 15 head-dimension and KV-head-count combinations,
  all 130 synthetic `+3.5 sigma` and `+5 sigma` cold needles pass immediately at `DEFAULT_PI_INIT`.
  Live model recall is gated separately by the forced-spill canary.
  `+5 sigma` needles also pass immediately when starting at `pi == PI_MAX`.
  HTTP responses (`/v1/chat/completions`, `/v1/completions`, `/v1/messages`,
  `/v1/responses`) emit `X-RustyMetal-Kv-Spill: <reason>;mass=<f32>;churn=<u32>;top_k=<k>;total_blocks=<b_t>`
  (`reason` in `{kv_spill, ctx_shift, escalated_exact}`, exposed via `Access-Control-Expose-Headers`) with
  Prometheus series `rustymetal:kv_spill_{events_total,page_ins_total,page_outs_total,transcoded_v2b_total,escalated_exact_total,bytes}`
  (and per-model router `rustymetal:model_kv_spill_*`), and `ResponseStore` retains full prompt+output
  `Vec<u32>` turn transcripts for opt-in turn-boundary lossless recall on `/v1/responses`
  (`kv_spill_escalate_exact: true` with `previous_response_id`, emitting `escalated_exact` and bypassing
  prefix cache and sparse/spilled KV; `kv_spill_escalate_exact: true` without `previous_response_id`
  returns HTTP 400 `"kv_spill_escalate_exact requires previous_response_id"`).

The Qwen3.5 and LFM2-MoE serving fixtures compare dense `SealedTq4` lossless NVMe spill
(`kv_spill_transcode_v2b: false`) against the same paged configuration with spilling disabled.
Greedy text and returned token log probabilities match at prefill and after an exact-anchor
continuation that recalls pages. The sparse spill fixtures exercise cold-page routing and check
the same outputs across independent spill runs. Cold-page routing applies a score penalty, so the
sparse replay check compares runs with the same spill configuration.

### Fast paged dense attention

On Apple7 or newer (`ctx.caps.simdgroup_f16_f32`), Fast GPU paged full-causal
dense attention (`Prim::FastKvAttentionPaged { scale_bits, block_size, max_tk, flash_fallback }`,
`Array::try_fast_kv_attention_paged` with `flash_fallback: false` and `Array::try_fast_kv_attention_paged_with`
setting `flash_fallback = (attn == AttnImpl::Flash)`, `prim_code = [63, 0]`, `eval/fast_attn_paged.rs`)
uses split-K decode (`t1_attn_flash_decode_paged_d{64,128,256,512}_{f32,f16,bf16,f32_kvf16,f32_kvbf16}`
in `flash_decode_paged_t1.metal`, 128 threads, reusing `t1_attn_flash_decode_reduce_{f32,f16,bf16}`
when `splits > 1` or writing output directly in 1 dispatch when `splits == 1`) for
head dimensions 64, 128, 256 and 512 up to 15 queries (`Tq < 16`), including 16 queries
when the prefill grid `ceil(Tq / br) * (B * H)` (`br = 32` for `D <= 128`, `16` for `D >= 256`)
has fewer than 64 threadgroups (`select_paged_dense_dispatch`). Other eligible shapes
use half-staged `simdgroup_matrix` prefill (`t1_attn_flash_prefill_paged_d{64,128}_*` in
`flash_attn_paged_t1.metal` with `BR = 32, BC = 32`, 128 threads; `t1_attn_flash_prefill_paged_d{256,512}_*`
in `flash_attn_paged_wide_t1.metal` with `BR = 16`, `BC = 32` / 128 threads at `D = 256` and
`BC = 64` / 256 threads at `D = 512`). Unsupported head dimensions, non-`simdgroup_f16_f32` devices,
and pipelines whose `max_total_threads_per_threadgroup() < threads` fall back to T2
`Prim::FlashAttentionPaged` (profile label `"t1_attn_flash_paged_t2_flash_fallback"`) when
`attn == AttnImpl::Flash`, or to T2 exact `Prim::KvAttentionPaged` (profile label
`"t1_attn_flash_paged_t2_fallback"`) when `attn == AttnImpl::Exact` (fast T1 label
`"t1_attn_flash_paged"`). CPU evaluation fails closed with
`"FastKvAttentionPaged is GPU-only (ExecMode::Fast)"` and autodiff refuses with
`"autodiff requires ExecMode::Exact (T2)"`. Each sequence's visible interval ends at
`min(seq_len, offset + query_index + 1)`. Both `seq_len` and `offset + Tq` obey the T1 logical
endpoint limit `u32::MAX - 1024` (`check_t1_logical_endpoint`), with 64-bit pool and partials indexing.

Block-table permutations, copy-on-write, repeat evaluation, and masked stale or
future KV values preserve output bits. Prefill zero-fills inactive staged rows,
clamps non-finite staged `half4` lanes to `0.0h` before MMA while tracking the earliest
non-finite key (`tile_nonfinite`) and per-row non-finite queries (`q_nonfinite`), and
recomputes only affected rows with visible-only scalar arithmetic so unaffected earlier
rows preserve MMA bits. Empty or NaN results use the canonical quiet NaN of the output
dtype (`t1_store_exact<QT>`). Split-K partials are bounded by `min(128 MiB, max_buffer_length)`
(including `alloc::bucket(part_bytes) <= max_buffer_length`), and all inputs/outputs are checked
against `max_buffer_length`.

Relative to exact, the dense finite-data bound is
`abs(got - ref) <= tol + tol * abs(ref)`. Decode uses 1e-4 for F32,
2e-3 for F16 and F32/kvF16, and 2e-2 for BF16 and F32/kvBF16. With
half-finite inputs, prefill uses 3e-3, 4e-3 and 2e-2 respectively.

### Exact / CPU paged flash attention (`Prim::FlashAttentionPaged`)

`Array::try_flash_attention_paged` (`Prim::FlashAttentionPaged { scale_bits, block_size, max_tk }`,
`prim_code = [66, 0]`, `FlashPagedParams` 44-byte ABI checked by `flash_paged_params_layout`,
`msl/flash_attention_paged.metal`, lazy `Domain::FlashPaged`) implements
T2 online-softmax flash attention directly over `[num_blocks, Hkv, block_size, D]` paged pools
for `D <= 512` (`flash::MAX_D`) across all 5 dense KV dtype pairs (`f32`, `f16`, `bf16`,
`f32_kvf16`, `f32_kvbf16`, 75 T2 pipelines). Each sequence `s` has visible keys
`j < min(offsets[s] + i + 1, seq_lens[s])` (Invariant I1: stale tail rows and OOB blocks are
never read). Decode (`Tq <= 4`, 128 threads, grid `(max_nseg, ceil(G * Tq / R), B * Hkv)`)
skips K/V loads on segments with `js >= seq_lens[s]` (`m = -inf, l = 0`) and merges partials
via `flash_combine_{f32,f16,bf16}` (`mode = 1` direct output when `max_nseg == 1`); prefill
(`Tq > 4`, 128 threads for `f32/f32` `D <= 128`, 256 threads otherwise, failing closed if
`nt > pipe.max_total_threads_per_threadgroup()`) uses the register-tiled 16-row (`D <= 256`) and 8-row (`257 <= D <= 512`) schedules
reusing `threadgroup uint rw[KC]` (`<= 20.9 KiB` TG SRAM). CPU runs
`reference::flash_attention::flash_row_segments` per row. Output is strictly **0-ULP**
`GPU == CPU == contiguous try_flash_attention` (own T2 definition per
[FP_CONTRACT_FLASH_KV.md](../FP_CONTRACT_FLASH_KV.md), not `0-ULP` vs `KvAttentionPaged`).

- Kernel/op `D > 512`: `Error::InvalidArgument(format!("flash_attention_paged: head_dim {d} exceeds MAX_D (512)"))`.
- Serve/CLI/pool `D > 512`: `Error::Unsupported(format!("paged_kv: --attn flash requires head_dim <= 512 (got {d})"))`.
- Autodiff: `Error::Unsupported("autodiff through FlashAttentionPaged is not supported")`.
- Paged `Tq4`/`TqK8V4` with `AttnImpl::Flash` in Exact/CPU mode routes `Tq > 4` fitting `128 MiB`
  (`paged_prefill_fits`) to `T2FlashPrefillDecoded` (`0-ULP` GPU == CPU), else (`Tq <= 4` or
  `> 128 MiB`) to `KvTq4AttentionPaged`; boundary-Q8 layers forward `attn`. Fast GPU sealed KV
  (`SealedTq4` / `TqK4V2` / `TqK3V2`) accepts both `Exact` and `Flash`.

**Not promised.** Closeness of any opt-in mode to the full model; re-positioned (StreamingLLM) keys; window,
affine-quantised, or non-eligible recurrent (pure-Mamba Nemotron-H / `Qwen4` / `Inkling2` / `Glm5` / `NemoChonk` /
`DeepSeek41`) paged KV; arbitrary-prefix truncation or fork of recurrent `PagedSeq` (`0 < n < len`); 0-ULP of
Fast-tier paged attention against Exact attention; 0-ULP of paged `Tq4` / `TqK8V4` attention against contiguous
attention; 0-ULP of `gather_layer` against the pre-quant activation.

**Evidence (paged pool):** `rustymetal/tests/kvcache/paged_batch_decode/paged_kv_core.rs` (0-ULP GPU == CPU == contiguous
`try_kv_attention` with permuted block IDs, CoW forks, NaN tail rows, and non-contiguous index views; ragged batched decode
with forked sequences, 0-ULP vs single-sequence; no full-pool copy / bounded live bytes; RAII drop, `truncate`,
`fork_prefix`, rollback; refusal strings pinned; live-pool-alias refusal and rollback), `rustymetal/tests/kvcache/paged_batch_decode/paged_forward.rs`
(`forward_batch_tokens_paged` dense 0-ULP vs contiguous and `Tq4`/`TqK8V4` GPU == CPU parity, CoW fork rollback,
bucketed byte accounting, refusal guards), `rustymetal/tests/kvcache/paged_batch_decode/paged_fast.rs` (Slice 3 dense and
`Tq4`/`TqK8V4`/boundary-Q8 Fast paged decode & prefill parity, 7 `0-ULP` invariants, unsupported-`D` T2 fallback and
profile labels, CPU/autodiff/endpoint guards, `MiniCpm5` `output_gate` and LoRA under Fast), `rustymetal/tests/alloc_counters/paged_batch_zero_leak.rs` (zero buffer leak
across `PagedBatchWriteTx` commits and drops), `rustymetal/tests/cli_suite/kv_load_policy_boundaries.rs`
(`resolve_kv_at_load_for_paged` boundaries), `rustymetal/tests/kvcache/paged_batch_decode/mod.rs`
(`PagedKvPool` CoW fork, 0-ULP GPU == CPU, ragged batch decode vs single sequence with Fast parity),
`rustymetal/tests/kvcache/paged_batch_decode/paged_flash.rs` (`Prim::FlashAttentionPaged` 0-ULP GPU == CPU ==
contiguous across all 5 dense dtype pairs, `D <= 512`, ragged/CoW/NaN tails, `D > 512` and autodiff guards,
Fast `t1_attn_flash_paged_t2_flash_fallback`, Exact/CPU paged `Tq4`/`TqK8V4` `T2FlashPrefillDecoded` + `128 MiB`
fallback, and Fast GPU sealed Flash), `rustymetal/tests/kvcache/paged_batch_decode/paged_nemotron_h.rs`,
`rustymetal/tests/kvcache/paged_batch_decode/paged_nemotron_h_fast.rs` (Nemotron-H & Nemotron-H-MoE
Fast dense paged KV parity vs contiguous Fast, resident one-slot single-flush decode timeline, D=8 T2 fallback, and CoW),
`rustymetal/tests/kvcache/paged_batch_decode/paged_muse.rs`,
`rustymetal/tests/kvcache/paged_batch_decode/paged_muse_edge.rs` (Muse-Glimmer dense paged KV `0-ULP` (`to_bits()`) GPU == CPU == contiguous across `Exact`/`Flash` on the tested matched-span/finite-SWA-history fixtures, store dtypes, `attn_gate` variants, LoRA, SWA wraparound/rewind/CoW, masked future `NaN`/`+Inf` on Exact global prefill (`to_bits()`), `BF16` separate `sigmoid_f32` cast discriminator, Fast GPU roundoff (`max abs diff <= 0.02 * max(1, max_finite(abs(exact)))` vs paged Exact) and T1 dispatch check (`1` global `t1_attn_flash_paged` + `3` SWA `t1_flash_decode_batch`), and `alloc::fault` rollback),
`rustymetal/tests/kvcache/paged_batch_decode/paged_llama4.rs`,
`rustymetal/tests/kvcache/paged_batch_decode/paged_llama4_special.rs` (Llama 4 dense paged KV: `0-ULP` (`to_bits()`) GPU == CPU == contiguous across `Exact`/`Flash` (`C == 0`), mixed `store_dt`, `use_qk_norm`, `rope_freqs.weight`, per-slot NoPE temperature elision, multi-seam `m > C`, chunk-seam radix forks, open-chunk rewinds, and LoRA; plus bounded Fast GPU parity `<= 2e-2 * max(1e-3, max_finite(abs(Exact)))` with `t1_flash_decode_batch` / `t1_flash_attn` / `t1_attn_flash_paged` dispatch and zero `BF16 -> F32` widening Cast verification in `paged_llama4.rs:332-395`),
`rustymetal/tests/serve/paged_kv.rs`, `rustymetal/tests/serve/paged_kv_fast.rs`,
`rustymetal/tests/serve/paged_kv_flash.rs`, `rustymetal/tests/serve/paged_kv_nemotron_h.rs`,
`rustymetal/tests/serve/paged_kv_muse.rs`, `rustymetal/tests/serve/paged_kv_llama4.rs`,
`serve/paged/muse_tests.rs`, `serve/loader/tests_llama4*.rs`, `kvcache/pool/swa_tests.rs`,
`kvcache/pool/irope_tests.rs` (including injected `alloc::fault` rollback + `0-ULP` retry on donated `WriteSlice`, seam-close, and seam-cross at `irope_tests.rs:112-207`),
`rustymetal/tests/cli_suite/paged_kv_cli.rs`,
`rustymetal/tests/serve_router/router_config.rs`, `serve/config/tests.rs`, `serve/profile/tests.rs`
(`paged_kv_blocks_tuned_flash_attn`, `resolve_router_attn_and_windowed_auto_kv_normalization`),
`eval/fast_attn_paged.rs` unit tests, `kernels/src/lib.rs` (`flash_paged_params_layout`, `Domain::FlashPaged`),
`kernels/tests/tq4_t1.rs` (paged `T1PagedAttnParams`/`T1Tq4DecodeParams` `sizeof`,
`ulong` `k_end`, canonical qNaN, `Tq = 16` paged decode), `kernels/src/bin/spillcheck.rs` (44 paged decode pipelines, 51 paged sealed/dyadic pipelines
via `--paged-sealed`, all 65 contiguous dyadic pipelines via `contiguous_dyadic_kernel_names`
and `dyadic_spill_audit_has_zero_spills_and_fits_sram`, and all 29 contiguous sealed decode/merge
pipelines via `contiguous_sealed_decode_kernel_names`),
`kvcache/tq4/paged_sealed/{tests,neon_route}.rs`, `crates/metal/src/neon.rs` (`xor_popcount`),
and the `kvcache::pool` unit tests in `kvcache/pool/tests.rs` (including `paged_write_tx_alloc_fault_rolls_back_and_preserves_siblings`).

Slot and prompt-cache restore use the same stride-span limit as live arrays, including for
zero-length trimmed payloads. See [KV persistence](../SERVE_PERSISTENCE.md#file-format-and-fingerprint).

**Evidence:** `rustymetal/tests/kvcache/` (`main.rs`, `models.rs`), `rustymetal/tests/kvcache/shrink.rs`, `rustymetal/tests/memory_budgets/indexing.rs`, and the `reference::kvcache` tests: KV quantise GPU == CPU ==
`reference::quant::quantize` (all dtypes, groups 32/64, bits 4/8, ±0, subnormals, constant groups, non-finite
poison); KV attention GPU == CPU == a hand-written reference over the visible set, in every mode and dtype,
single and multi-row, with the ring wrapped many times; window cache == full cache + window mask (decode, S = 0);
window ≥ length == full cache; quantised attention == attention over the dequantised copy; the multi-row schedule == the per-row kernels
(with forced -0 chains and 0 · inf at invisible keys); chunked == one-shot
prefill on synthetic models in every mode; split multi-row blocks == one block; a failed chunked call (a
persistent OOM too) keeps the length and visible rows; a retry equals a fresh run; ring layouts one row too small for a
multi-row call refused; measured growth/rollback-copy peaks == the estimate; bounded live buffers over 10k+ decode steps; single-sequence ring no-hole property and shrink 0-ULP identity (`GPU == CPU == unshrunk`) across full, Q8, window/sinks, hybrid linear-attention, and rollback modes, with `POOL` bypass, peak-estimate bound, MLA fail-closed refusal, and 1000-step in-place write preservation (`rustymetal/tests/kvcache/shrink.rs`, `kvcache::shrink` unit tests); `take_rows` raw `U32`/`BF16` bit-pattern preservation including sNaN/qNaN payloads, `±0`, and subnormals (`rustymetal/tests/memory_budgets/indexing.rs`); the
mutation checks listed there.


## Logit selection during speculative capture

`LlamaModel::forward_batch_tokens_selected` emits every logit row for slots with
`all_rows_per_slot[s] = true` and the last row for slots with it set to `false`, in slot order.
The single-slot speculative path and per-slot fallback pass that selection to
`KvCache::forward_speculative_with_last_only` — except that for sealed KV caches, a slot with
`all_rows_per_slot[s] = false` (`last_only = true`, both at `B == 1` and in the
`sealed || !generic_gqa_batch()` per-slot loop in `nn/batch_decode.rs`) bypasses
`forward_speculative_with_last_only` and calls plain `LlamaModel::forward(..., last_only)` so
non-speculative sibling slots (such as `> 16`-token forced or piggyback runs) do not spuriously enter
sealed-verify mode. In multi-adapter `serve` batches (`serve/lora_set.rs` `GroupBatch::run`),
`group_capture_spec` is likewise scoped per adapter group to
`self.capture_spec_steps && flags.iter().any(|&f| f)`. Otherwise `forward_speculative_with_last_only`
still captures applicable recurrent, PLE, and Inkling 2 shortconv step states for the full token span
(Inkling 2 always enables `capture_spec_steps` and records all `t + 1` boundary windows `0..=t` in
`KvCache::commit_inkling2_speculative`, allowing `truncate_inkling2_speculative` to restore
the exact shortconv window at any accepted boundary `base_len..=self.len`). The public
`KvCache::forward_speculative` requests all rows.

### Checkpoint profile KV calibration

The explicit Fast GPU checkpoint calibration (`preflight/autotune/calibrate.rs`,
shared `LiveCalibrationModel` / `sparse_probe_eligible` in `serve/profile/unified.rs`,
used by `tune`, `serve`, `generate`, and `bench`) primes the 16 unquantised sink rows (`SINK_ROWS`),
prefills three 64-token blocks (`PREFILL = 3 * SEAL_ROWS`, `prefill_chunk = Some(64)`),
then compares 16 single-token decode logits (`STEPS = 16`, `REQUIRED_CONTEXT = 224`
checked against `max_position_embeddings`) on the same token trajectory (greedy tokens
selected by the unquantised arm, breaking ties toward the lowest token ID). It compares
unquantised KV against sealed TQ4 (`SealedTq4`), then against sealed TQ4 with
`DyadicDeltaMode::PhaseSmooth` sparse routing where eligible. The sparsity probe keeps
one sealed block locally (`SPARSE_TOP_K = 1`, not persisted as `kv_sparse_top_k`) so
three sealed blocks can exercise routing. Structural `KvModelTopology` (zero model-family
string literals, enforced by `policy::no_model_names_in_kv_policy`) and cache
configuration guards determine eligibility: sealed probing requires global KV layers, no
latent MLA, `max_position_embeddings >= 224` (when set), and
`tq4_mode_for_model == KvQuant::SealedTq4`; `PhaseSmooth` additionally requires
`allows_unsupervised_sparse(1, 1, 2)` and independent `FullGlobal` layers that allow 2-bit
V and do not bypass sparse routing.

For each decode step, subtract each arm's own maximum in host `f64`, sum the
owned T0 exponentials (`reference::rope::exp_f64`) in vocabulary order, then subtract the
owned T0 logarithm (`reference::rope::ln_f64`) of that sum to obtain each centered log
probability. Accumulate `KL(P_unquantised || Q_candidate) = sum P * (log P - log Q)`
in vocabulary order, fail closed on non-finite KL, empty logits, length mismatch, or
non-finite logits, and clamp negative round-off to zero. A candidate must have mean KL at
most `0.025` nats and maximum single-step KL at most `0.05` nats. Phase-smooth has to pass
the same comparison against the unquantised baseline after sealed TQ4 passes (setting
`kv_sparse_delta = Some("phase-smooth")`). The profile records `kv_probe_mean_kl` for the
last comparison that ran.
