# FP Contract — Block-H64 Stage-1 TurboQuant KV Cache (`Tq4`, `TqK8V4`, and Sealed Profiles)

Companion to [FP_CONTRACT.md](FP_CONTRACT.md) ("KV cache modes") and [fp-contract/kvcache.md](fp-contract/kvcache.md) (including [Sealed Block-H64 global KV](fp-contract/kvcache.md#sealed-block-h64-global-kv)).
Covers Stage-1 Block-H64 TurboQuant (no Stage-2 QJL residual) for `D in {64, 128, 256, 512}`.

- **Reference:** `crates/reference/src/tq4.rs` (`reference::tq4`)
- **T2 Exact MSL:** `crates/kernels/src/msl/kv_tq4.metal` and `crates/kernels/src/msl/kv_sealed_tq4.metal` (`Domain::Tq4Kv`)
- **T2 Exact CUDA:** `crates/kernels/src/cuda/kv_tq4.cu` and `crates/kernels/src/cuda/kv_tq4_codec.cuh` ([CUDA Exact quantization](fp-contract/quant.md#cuda-exact-quantization))
- **T1 Fast MSL:** `crates/kernels/src/msl/fast/flash_decode_tq4_t1.metal` (`Domain::FastTq4`), plus `crates/kernels/src/msl/fast/flash_decode_sealed_tq4_t1.metal`, `crates/kernels/src/msl/fast/flash_prefill_tq4_t1.metal`, `crates/kernels/src/msl/fast/flash_decode_dyadic_tq4_t1.metal`, `crates/kernels/src/msl/fast/paged_dyadic_route_t1.metal`, and `crates/kernels/src/msl/fast/flash_decode_paged_sealed_tq4_t1.metal` (`Domain::SealedTq4Fast`)

---

## 1. Arithmetic & Intrinsic Rules

1. **Rust reference (`reference::tq4`):** All floating-point arithmetic uses `reference::ops::{add, sub, mul, div, sqrt}` (IEEE binary32 RNE with Apple-GPU DAZ/FTZ tininess-before-rounding). Never raw `+ - * /` on `f32`, never `sqrt_f64`, never `f32::sqrt`.
2. **T2 Exact MSL (`msl/kv_tq4.metal`):** Compiled under `msl/prelude.metal` (`#pragma METAL fp math_mode(safe)` and `#pragma METAL fp contract(off)`). Uses bare `sqrt(sq)` and `/` only; `precise::` and `fast::` are forbidden outside `msl/fast/`. Do not use C99 `#pragma STDC FP_CONTRACT OFF`.
3. **T1 Fast MSL (`msl/fast/flash_decode_tq4_t1.metal`):** Outside T2; chip/OS-deterministic. `precise::sqrt` is permitted only here (for encoder `inv_norm` / fused ops if needed).
4. **64-bit GPU offsets:** Every byte/element offset into KV planes and scratch/partials buffers in both `msl/kv_tq4.metal` and `msl/fast/flash_decode_tq4_t1.metal` uses `ulong` (at `D=512, Hkv=8, T=1M`, `qs` reaches `2 GiB` / `8 GiB` byte offsets).

---

## 2. Pinned `f32` Lloyd-Max LUT (`Beta(31.5, 31.5)`)

Single frozen table in `crates/reference/src/tq4.rs` and `msl/kv_tq4.metal`. Never derive `T` from `C`.

- **Centroids `C[8..=15]` (`f32` bit patterns):**
  `0x3c82689c, 0x3d44f9cb, 0x3da686c9, 0x3dee909b, 0x3e1ea4cc, 0x3e4ba0f2, 0x3e817de8, 0x3ea95e22`
- **Antisymmetric mirror:** `C[7 - j] = -C[8 + j]` via bit-31 XOR (`0x8000_0000`), yielding
  - `C[0] = 0xbea95e22`, `C[1] = 0xbe817de8`, `C[2] = 0xbe4ba0f2`, `C[3] = 0xbe1ea4cc`
  - `C[4] = 0xbdee909b`, `C[5] = 0xbda686c9`, `C[6] = 0xbd44f9cb`, `C[7] = 0xbc82689c`.
- **Thresholds `T[0..=6]` (`f32` bit patterns):**
  `0x3d03170c, 0x3d8481d7, 0x3dca8bb2, 0x3e0af68d, 0x3e3522df, 0x3e674e61, 0x3e956e05`
- **3-step branchless quantiser (ties `a >= T[i]` map to upper bin; strict `u < 0.0f` sign test so `-0.0f` and `+0.0f` both map to bin `8`):**
  ```c
  float a = fabs(u);
  uint idx = (a >= T[3]) ? 4u : 0u;
  idx += (a >= T[idx + 1u]) ? 2u : 0u;
  idx += (a >= T[idx]) ? 1u : 0u;
  uint q = (u < 0.0f) ? (7u - idx) : (8u + idx);
  ```

---

## 3. `SplitMix64` Rademacher Seed Keying

```rust
key = (kv_source_layer as u64) << 32
    | ((kv_head as u64 & 0xffff) << 16)
    | ((blk64 as u64 & 0x7fff) << 1)
    | (is_v as u64);
mask = splitmix64(key);
```

where `splitmix64` matches `crates/reference/src/rng.rs:8-13`:
```rust
let mut z = key.wrapping_add(0x9e37_79b9_7f4a_7c15);
z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
z ^ (z >> 31)
```

- **Host validation (`seed_key`, pre-pack):** Reject `kv_source_layer > u32::MAX`, `kv_head >= 65536`, `blk64 >= 32768`, or `is_v > 1` with
  `"tq4: seed field out of range: layer={layer} head={head} blk64={blk64}"` (the rejected `blk64` is the argument).
- **Head shape (`check_heads`):** Reject `h == 0`, `hkv == 0`, or `h % hkv != 0` with the same prefix and `blk64=0` hardcoded:
  `"tq4: seed field out of range: layer={layer} head={head} blk64=0"`.
- **Head dim (`check_head_dim`):** `D` outside `{64, 128, 256, 512}` is
  `"kv_tq4: head_dim {d} is not supported in Slice 1 (expected 64, 128, 256, or 512)"`.
- **Sign application:** Dim `i` (`0..64`) flips `f32` bit 31 (`bits ^ 0x8000_0000`) iff `(mask >> i) & 1 == 1` (pure bit op, no flush).
- **Golden masks:**
  - `(0, 0, 0, 0) -> 0xe220a8397b1dcdaf`
  - `(0, 0, 0, 1) -> 0x910a2dec89025cc1`
  - `(7, 3, 1, 0) -> 0xd7c726d15ecb916e`
  - `(31, 7, 3, 1) -> 0x049f07b4a886f0fa`
  - `(3, 0, 0, 0) -> 0x4fad8879896d31fb`

---

## 4. `Block-H64` Butterfly & Balanced Fold Tree

Each 64-dim block maps onto 16 lanes (`sub = lane & 15`, `dim = 4 * sub + c` for `c in 0..4`):

- **Forward (`R_X = 0.125 * H_64 * diag(s_X)`):**
  1. Sign-XOR bit 31 by `mask` bit `dim`.
  2. Local `H_4`:
     `a0 = add(v0, v1); a1 = sub(v0, v1); a2 = add(v2, v3); a3 = sub(v2, v3);`
     `o0 = add(a0, a2); o2 = sub(a0, a2); o1 = add(a1, a3); o3 = sub(a1, a3);`
  3. Inter-lane `H_16` for `m = 1, 2, 4, 8`:
     `peer = simd_shuffle_xor(v, m);`
     `v = ((sub & m) != 0) ? sub(peer, v) : add(v, peer);` (never `sub(v, peer)`).
  4. Scale: `mul(v, 0.125f)` (`0.125 = 2^-3`, exact).
- **Inverse (`R_V^T = diag(s_V) * 0.125 * H_64`):** steps (2) -> (3) -> (4) -> sign-XOR last.
- **Write-only balanced fold tree (`tq4_sub_sum<16>`, never `simd_sum` across 2 blocks/SG):**
  `t2_pairwise_dot4(a, b) = add(add(mul(a0, b0), mul(a1, b1)), add(mul(a2, b2), mul(a3, b3)))`,
  followed by 4 butterfly `add` stages `m = 1, 2, 4, 8` (`t = add(t, simd_shuffle_xor(t, m))`).
  Attention dot products remain `dot_chain`.

---

## 5. Encode, Poison/Zero-Norm Guards, Decode & Attention

Given rotated 64-dim block `rx`:
1. `sq = tree_dot(rx, rx)`.
2. **Non-finite guard (before `sqrt`/`rsqrt`):** if `!isfinite(sq)` -> `meta = 0x7e00` (`CANONICAL_NAN_F16`), `qs = 0`.
3. **Zero-norm guard (before `sqrt`/`rsqrt`, inclusive `<=`):** if `sq <= 1e-30f` -> `meta = 0x0000` (`+0.0h`), `qs = 0`.
4. `inv_norm = div(1.0f, sqrt(sq))`.
5. `u_i = mul(rx_i, inv_norm)`; quantise `u_i` with the 3-step branchless search and strict `u_i < 0.0f` sign test -> `q_i in 0..=15`.
6. `c_i = C[q_i]`; `num = tree_dot(rx, c)`, `den = tree_dot(c, c)`.
7. If `den <= 1e-30f || num == 0.0f` -> `meta = 0x0000`, `qs = 0`. (Note: `den <= 1e-30f` is unreachable for H64, retained for future tails.)
8. `sigma = div(num, max(den, 1e-30f))` (sign is **not** clamped; negative `num` yields negative `sigma`).
9. `h = f32_to_f16(sigma)` (RNE). **Overflow poison:** if `!isfinite(f16_to_f32(h))` (`|sigma| >= 65520.0f`) -> `meta = 0x7e00`, `qs = 0` (never store `±Inf`).
10. Pack 8 nibbles LSB-first per `u32` (`qs`: `D/8` words), store `meta`: `D/64` `f16` values.

- **Decode:** `scale = f16_to_f32(meta)`; `d_i = canon(mul(scale, C[q_i]))`. Guarded zero-norm blocks (`meta = 0x0000, qs = 0`) decode to `-0.0` per dim (`mul(+0.0, C[0])`). Poisoned blocks (`meta = 0x7e00`) decode to `CANONICAL_NAN_F32`.
- **`Tq4` attention (`T2Exact`):** rotate `q` with `h64_forward(..., is_v = false)`, run `reference::kvcache::attention_row` over decoded `k_hat, v_hat`, apply `h64_inverse(..., is_v = true)` in `f32`, then `spec.dt.store`.
- **`TqK8V4` attention (`T2Exact`):** K uses existing unrotated `KvQuant::Q8` verbatim (`q` unrotated); V uses `Tq4` (`is_v = true`) with the `R_V^T` epilogue.
- **`Tq4` / `TqK8V4` flash prefill (`T2FlashPrefillDecoded`, `AttnImpl::Flash`, `fast_attn = false`, `Tq > 4`, full cache only):** defined as the 4-step schedule:
  1. `KvTq4Decode` to activation dtype (`k_hat`, `v_hat` for `Tq4`; `v_hat` for `TqK8V4`).
  2. For `Tq4`, `KvTq4Rotate` forward (`is_v = false, inverse = false`) on `q`; for `TqK8V4`, `KvDequantize` (`KvQuant::Q8`) on `k` (with `q` unrotated).
  3. `Array::try_flash_attention` with `AttnMask::Causal { offset, window: 0 }`.
  4. `KvTq4Rotate` inverse (`is_v = true, inverse = true`) on the flash output.
  Per [FP_CONTRACT_FLASH_KV.md](FP_CONTRACT_FLASH_KV.md), this combination is **its own T2 numerical definition** (`0-ULP` GPU == CPU under the 4-step schedule above); it is **not** `0-ULP` equal to `T2Exact` (`KvTq4Attention`). Windowed flash over `Tq4`/`TqK8V4` is refused with `Error::Unsupported`.

---

## 6. SoA Split-Plane Layout & Tolerances

- `qs`: `Dtype::U32`, `[1, Hkv, rows, D/8]` (contiguous) or `[num_blocks, Hkv, 256, D/8]` (paged), 8 nibbles/word LSB-first.
- `meta`: `Dtype::F16`, `[1, Hkv, rows, D/64]` (contiguous) or `[num_blocks, Hkv, 256, D/64]`.
- Cost: `34 B / 64 dims` (`4.25 bpw`, `3.76x` vs `BF16`).
- **T2 Exact (`reference::tq4` <-> `msl/kv_tq4.metal`):** strict **0-ULP** (`to_bits()`) on `qs`, `f16 meta`, decoded 64-dim blocks, and full attention output across `D in {64, 128, 256, 512}`, including `NaN`, `±Inf`, `±0.0`, `1e-35`, and `65520.0`.
- **T2 paged scores (`kv_tq4_scores_impl`):** the kernel returns without writing when `P.d > 512` or (`PAGED` and `P.block_size == 0`). A visible paged lane whose block index is `>= max_blocks`, or whose block-table entry is `>= num_blocks`, stores `T::store(-INFINITY)` in that score and returns. It does not leave the lane untouched.
- **T1 Fast (`msl/fast/flash_decode_tq4_t1.metal`, `Domain::FastTq4`):** outside T2; chip/OS-deterministic. Paged launches with `block_size == 0` return before the key loop. Online softmax uses a `has_key` latch (the first key initialises `m`, including a score of `0`), not `l > 0`. NaN meta (`f16` payload, `t1_is_nan_f16`) and NaN scores (`t1_is_nan_f32`, not Metal `isnan`) poison the split; poisoned partials and the reduced output store canonical `f32` NaN `0x7fc00000` before the dtype store.
- **T1 dispatch:** Contiguous Fast GPU attention with `D in {64, 128, 256, 512}` uses
  `T1FlashDecode` through 16 query rows and `T1FlashPrefillDecoded` from 17 rows. The prefill
  path decodes K/V, calls Fast flash attention, and inverse-rotates the V-space output.
  Paged GPU flash decode retains its four-row cap.
- **Affine-prim refusals (these kernels are not the affine KV prims):** `Prim::KvQuantize`, `Prim::KvDequantize`, and `Prim::KvAttention` (including `AttnImpl::Flash`) return `Error::Unsupported` with `"kv_quantize: {quant:?} requires TQ4 SoA ops"`, `"kv_dequantize: {quant:?} requires TQ4 SoA ops"`, or `"kv_attention: {quant:?} requires TQ4 SoA ops"` for all non-affine modes (`KvQuant::{Tq4, TqK8V4, SealedTq4, TqK4V2, TqK3V2}`; unresolved `KvQuant::Auto` fails `Quant::check` first) (`kvcache/ops.rs`). `flash::kv_supported` accepts full-cache `Tq4` / `TqK8V4` (routed through `T2FlashPrefillDecoded` in §5) and refuses windowed caches with `Error::Unsupported`; sealed caches bypass `flash::kv_supported` in `KvCache::attend` and dispatch directly to `tq4::sealed::attend`; the affine `Prim::KvAttention` flash encoder refuses any non-affine quant with `Error::Unsupported("flash attention over TQ4 KV cache is not wired in Slice 1")` (`flash.rs`).
- **Pinned Slice-1 & sealed strings (`kvcache/tq4/mod.rs`, `kvcache/tq4/sealed.rs`):** `ERR_SWA_WINDOW_SHIFT` is `"kv_tq4: sliding-window (--kv-window), per-layer SWA, and --context-shift are not supported in Slice 1"`; `ERR_VISION_NONCAUSAL` is `"kv_tq4: non-causal vision image spans over TQ4 KV cache are not supported in Slice 1"`; `ERR_BI_WINDOW` is `"kv_tq4: AttnMask::BidirectionalWindow is not supported (use dense attention)"`; `ERR_PAGED_DONATION` is `"PagedWriteTx: cannot mutate pool in place while external references to k_pool/v_pool (qs/meta) are live"`; `ERR_SEALED_REWIND` is `"KV rewind target precedes the sealed KV tail"`; `ERR_SEALED_PAGED` is `"sealed KV is unavailable in paged pools"` (returned by legacy `KvPlane::Sealed` plane helpers); `paged_sealed::ERR_MODE` is `"paged sealed KV requires Fast GPU execution"`; `paged_sealed::ERR_REPLAY` is `"paged sealed KV prefix ends inside a sealed page"`; `ERR_SEALED_VERIFY` is `"sealed KV verification supports at most 16 rows"` (`SEALED_VERIFY_MAX_ROWS = TAIL_ROWS - SEAL_ROWS = 16`, `max_sealed_verify_draft() = Some(15)` so `1 + draft_len <= 16`; `try_with_sealed_verify_batch` refuses length mismatches with `"sealed KV verify batch length mismatch ({}, {})"` — see [Sealed Block-H64 global KV](fp-contract/kvcache.md#sealed-block-h64-global-kv)).
- **v2 and v3 persistence (`kvcache/persist.rs`, `kvcache/tq4/persist.rs`, `serve/slot_store.rs`):** `KvCacheConfig::state_version()` selects version `3` when `quant.is_sealed()`, version `2` when `quant.is_tq4()`, and version `1` otherwise. `write_state` calls `write_layers_v2` for legacy TQ4 (`0 = None`, `1 = Single`, `2 = Split { qs, meta }`) and writes tag `3` (`TAG_SEALED`: `sealed_len`, `tail_len`, K/V code widths, and 5 trimmed arrays per side; or for Gemma 4 Fast shared-plane sealed layers with equal widths, high bit `0x80` on the V width byte, `rotary_half` `u64` LE, and only `sinks` + `tail` on V, aliasing packed planes from K on restore and failing closed with `"KV state: dyadic sparse attention does not support shared-plane sealed KV"` when `dyadic_sparse` is active) for sealed global layers alongside tag `2` (`SWA_RING_PLANE`, with rejected physical rows scrubbed to zero via `scrub_ring_rows`) for lossless SWA rings in v3. The serve `RMXKVST` header uses `FORMAT_VERSION = 3` and writes `state_version_for`. A non-TQ4/non-sealed fingerprint starts `v1;`. A legacy TQ4 fingerprint starts `v2;` and appends `;tq4_protect={0|1};tq4_schema=tq4_v1`. A sealed fingerprint starts `v3;` and appends `;tq4_schema=sealed_bms_h64_v1`. The header reader accepts `1..=3`; any other version is `"KV state file version {v}, this build reads versions 1..=3"`. A header that is not `state_version_for` is `"KV state file version {v} does not match cache mode (expected version {expected})"`. Hydrating a legacy TQ4 cache from a version other than 2 is `"KV state file version {version} cannot hydrate TQ4 KV cache (expected version 2)"`, and any version-3 mismatch is `"KV state file version does not match sealed KV mode"`. v3 restore also validates per-slot `(Hkv, D, store_dtype)` geometry and required attention planes (`validate_slots`).

---

### Legacy v2 boundary layouts

An older protected v2 state may use the physical attention endpoints for looped
Nanbeige, or the stack endpoints for Nemotron-H and LFM2. When those endpoints
differ from the current pair, the reader checks both layouts in one pass. In a
nonempty cache, a slot marked as attention must contain both K and V, even if all
present planes fit the current layout. A non-attention slot can omit both planes.
If the current layout fails validation and the legacy layout validates, the reader
drops the legacy buffers. Serve verifies the checksum, KV section, and cached token
count before replaying saved tokens into a fresh cache. Replay evaluates the cache
after each chunk. Each chunk is capped by the configured prefill chunk, when set,
and the replay memory ceiling (2,048 tokens on CPU), with a minimum of one token.

[Plane validation](../crates/rustymetal/src/kvcache/tq4/persist.rs) ·
[Serving restore](../crates/rustymetal/src/serve/slot_store.rs) ·
[Replay chunk policy](../crates/rustymetal/src/serve/profile.rs)

## 7. Slice-3 CLI / serve wiring, load-time policy, MLA auto-bypass & draft/MTP isolation

- **`--kv-quant` values and load-time resolution** (`kvcache/tq4/load.rs`, re-exported by `kvcache/store.rs`): `parse_kv_quant` accepts `auto`, `none`, `q8`, `q4`, `tq4`, `tq-k8v4`, `tq-k4v2`, `tq-k3v2`; unknown → `"KV storage {s:?}: expected auto, none, q8, q4, tq4, tq-k8v4, tq-k4v2 or tq-k3v2"`. `kv_quant_name` returns `"none" | "auto" | "q8" | "q4" | "q{bits}g{group}" | "tq4" | "tq-k8v4" | "tq-k4v2" | "tq-k3v2"` (both `Tq4` and `SealedTq4` report `"tq4"`). `generate`, `serve`, `bench`, `bench-decode`, `bench-prefill`, `bench-long`, `bench_matrix`, `long-context`, `eval-ppl`, and `kv_quality` resolve KV once at model load via `offload::cli::resolve_kv_at_load`:
  - On models matching `supports_sealed` (`Standard`, `Qwen35Hybrid`, `MiniCpm5`, `Gemma4`, `MuseGlimmer`, `Inkling2` with global attention, supported `sealed_head_dim`, no external/uniform window, and non-F32 store dtype), `tq4` upgrades to `KvQuant::SealedTq4` (and explicit `--[no-]kv-tq4-protect-boundaries` is refused with `Error::InvalidArgument`).
  - Fast GPU `--paged-kv` resolves `tq4` to `SealedTq4` and supports `tq-k4v2`, `tq-k3v2`, and `--kv-sparse-top-k` with sealed pages. Exact and CPU paging retain legacy `Tq4` and `TqK8V4` with `tq4_protect_boundaries`. See [Fast sealed-page routing and moments](fp-contract/kvcache.md#fast-sealed-page-routing-and-moments).
  - `auto` derives [`KvModelTopology`](../crates/rustymetal/src/kvcache/topology.rs) strictly from loaded tensors and layer hyperparameters (zero model-family string matching). When `!supports_sealed`, `slots == 0`, `has_latent_mla()`, or `global_kv_layers == 0`, it resolves to `none`. When `auto_kv_conservative()` holds (`!allows_v2b()`, `has_trained_indexer()`, or `is_narrow_bottleneck()` with `global_kv_heads <= 12` or `global_kv_dims <= 4_096`), it resolves via `preflight::autotune::solve_auto_kv_conservative` to `none` (when dense KV is `< 75%` of pool budget and F16 decode traffic is `< 15%` of weight traffic) or 4-bit `SealedTq4` (`tq4`, falling back to `none` if `SealedTq4` exceeds the pool while dense fits, never auto-downgrading to `tq-k4v2`/`tq-k3v2`). Otherwise (wide independent-K/V topologies without trained indexers), it resolves via `solve_auto_kv` to `none`, `tq-k4v2`, or `tq-k3v2` (failing closed if even `tq-k3v2` exceeds the pool budget), printing one notice to `stderr` (`resolve_kv_at_load_with_notice` suppresses pass-1 printing during two-pass `serve --slots auto` sizing).
  - Explicit `tq-k4v2` / `tq-k3v2` checks `topo.allows_v2b()` up front in `resolve_kv_at_load` (`offload/cli/kv_load.rs`) and fails closed with `Error::Unsupported` when global layers share `K=V` planes (`"kv_quant: 2-bit value quantization (tq-k4v2/tq-k3v2) is unsupported when global layers share K=V planes"`), on compressed MLA latent caches (`"... is unsupported on compressed MLA latent KV caches"`), or when no global independent-K/V layers exist (`"... requires global layers with independent K/V planes"`).
- **Boundary-layer protection flag `--[no-]kv-tq4-protect-boundaries`** (`offload::cli::parse_kv_flag`; `KvCacheConfig.tq4_protect_boundaries`, default **on** for legacy `Tq4` / `TqK8V4`): Runtime `KvCache::effective_layer_quant` uses Q8 for the first and last attention slots and the configured legacy TQ4 mode for the other attention slots (sealed modes leave SWA slots unquantised and protect 16 sinks + 80 tail rows in 16-bit instead). For Nanbeige the endpoints span the full logical stack, including repeated passes. For Nemotron-H and LFM2 they are the first and last blocks with an attention mixer. Explicitly passing the flag without `--kv-quant tq4|tq-k8v4` is refused (`validate_tq4_protect_flag` → `--kv-tq4-protect-boundaries requires --kv-quant tq4 or tq-k8v4`, CLI exit 2; also `serve --models-config` key `kv_tq4_protect_boundaries`, validated per model against its own/default `kv_quant`); passing it with sealed `tq4` is refused at load by `resolve_kv_at_load`.
- **Sparse KV flags `--kv-sparse-top-k N`, `--kv-sparse-delta off|diag|phase-smooth` & `--kv-sparse-router sub16|sub16-g4|simhash`** (`offload/cli.rs`, `offload/cli/kv_load.rs`, `serve/config.rs`, `examples/serve/main.rs`, `examples/generate/cli.rs`, `bin/cli/bench.rs`, `examples/kv_quality/main.rs`): `--kv-sparse-top-k N` is accepted by `generate`, `serve` (and `--models-config` integer `"kv_sparse_top_k"`, where `null` clears an inherited default and its `"kv_sparse_delta"` override), `bench`, `bench-decode`, `bench-prefill`, `bench-long`, `bench_matrix`, `long-context`, `eval-ppl`, and `kv_quality`. `DyadicSparseConfig::new` defaults to `DyadicRouterMode::Sub16` and `DyadicDeltaMode::Off`. `--kv-sparse-delta off|diag|phase-smooth` (default `off`) selects the summary logit correction mode on `generate`, `serve` (`--models-config` string `"kv_sparse_delta"`), `bench`, and `kv_quality`, requiring `--kv-sparse-top-k` (on `generate`, `serve`, and `bench`, orphan use exits `2` with `--kv-sparse-delta requires --kv-sparse-top-k`, and `serve --models-config` returns `Error::InvalidArgument` with the same message; on single-arm `kv_quality`, passing `--kv-sparse-delta`, `--kv-sparse-router`, or `--kv-sparse-tau-mass` without `--kv-sparse-top-k` prints `kv_quality: sparse ablation flags require --kv-sparse-top-k` plus usage to `stderr` and exits `2`; invalid values exit `2` with `--kv-sparse-delta: expected off, diag, or phase-smooth` or `--kv-sparse-router: expected sub16, sub16-g4, or simhash`). `--kv-sparse-top-k` requires `N >= 1` (`--kv-sparse-top-k must be >= 1`), Fast GPU execution, no external `--kv-window`, and no explicit `--[no-]kv-tq4-protect-boundaries`. Sealed KV requires an eligible model (`supports_sealed` and `KvModelTopology::allows_unsupervised_sparse`, which rejects trained sparse indexers and models whose every layer bypasses sparse routing, including `SlidingWindow(W)` with `W / 64 <= top_k + sinks + tail`), `--kv-quant` in `{tq4, tq-k4v2, tq-k3v2}`, and `--kv-dtype` in `{bf16, f16, default}`. Eligible Classic absorbed MLA uses the unquantised latent cache with omitted or `none` quantisation, including after the `tq4` / `tq-k8v4` bypass below. See the [Classic absorbed MLA numerical contract](fp-contract/kvcache.md#classic-absorbed-mla-sparse-kv-t0-reference-and-t1-decode). Single-model `serve` resolves contiguous sparse KV before draft loading (and paged sparse KV in `check_paged_startup` via `resolve_kv_at_load_for_paged`) and refuses it with `--embeddings`. `bench` refuses `--share` with sparse KV and appends `+sparse(k=N)` to the local KV label (`offload::cli::kv_mode_label` emits the same `+sparse(k=N)` suffix in `bench-decode`, `bench-prefill`, `bench-long`, and `long-context`). `long-context exact` refuses sparse KV. `kv_quality` (`examples/kv_quality/`) requires `--fast` for sparse decode (and also exposes `--exact`/`--t2`, `--attn exact|flash|auto`, `--decode-after <pos>`, `--kv-sparse-delta <off|diag|phase-smooth>`, `--kv-sparse-router <sub16|sub16-g4|simhash>` [default `sub16`, requiring `--kv-sparse-top-k` and mutually exclusive with `--arm`], `--kv-sparse-tau-mass <f32>` requiring `phase-smooth` and a finite positive `f32`, `--compare-exact`, repeatable `--arm <quant>[:sparse=<k>[:off|diag|phase-smooth]]` Fast-mode sweeps against a single cached unquantized baseline pass, skipping incompatible arms cleanly and refusing combinations with `--compare-exact` or single-arm KV flags, plus `--save-snapshot`/`--load-snapshot`, `--reuse-summaries`/`--rebuild-summaries`, `--ablation`, `--diagnose-pos`/`--diagnose-out`, and `--dump-kl`). `eval-ppl` requires `--prefill-chunk 1` and model input via `-m`.
- **Draft-model and MTP isolation (`for_draft`, `reject_tq4_draft_or_mtp`):** `KvCacheConfig::for_draft()` strips legacy `Tq4` / `TqK8V4`, sealed profiles (`SealedTq4` / `TqK4V2` / `TqK3V2`), and `Auto` (plus `tq4_protect_boundaries` and `dyadic_sparse`) so the draft and MTP caches stay unquantised (`BF16`/`F16`, avoiding the `store_dt(F32)` widening trap); affine quants are preserved. `serve` (`loader.rs`, `serve.rs`, `spec.rs`, `tick.rs`, `admit.rs`, `slot_ops.rs`) and `generate` (`spec.rs` `DraftModelProposer::new`, `generate_speculative_chain`) build draft/MTP caches from `kv_cfg.for_draft()`. A cache constructor, `MtpState::read_state`, `SlotDraftState::new`, `check_draft_arch`, or `DraftModelProposer::new` handed any legacy TQ4, sealed, `Auto`, or `dyadic_sparse` config directly refuses fail-closed with `Error::InvalidArgument("kv_quant tq4: draft-model and MTP KV caches must remain unquantised (BF16/F16)")` (`ERR_DRAFT_MTP_TQ4`).
- **Compressed-MLA auto-bypass (`resolve_kv_config` / `resolve_kv_config_with_notice`):** on `DeepSeek2` or `GLM-5` (`model.arch_caps().kv.bypass_tq4_to_latent`), `tq4` / `tq-k8v4` is auto-bypassed (`quant = None`, keeping `store_dt` and avoiding the `store_dt(F32)` widening trap): `resolve_kv_config` returns `Some("preflight: note: --kv-quant {mode} bypassed on compressed MLA latent cache (keeping {store_dt} c_kv + k_rope)")` (`kvcache/tq4/load.rs:74-94`), and `resolve_kv_config_with_notice` / `offload::cli::resolve_mla_bypass_with_hook` strips the `"preflight: note: "` prefix and writes one re-entry-guarded single-line `stderr` hook notice via `metal::host::diag_hook::emit_mla_bypass_notice_to` with `&mut std::io::stderr()` (`kvcache/tq4/load.rs:98-117`, `offload/cli/kv_load.rs:29-30`, `crates/metal/src/diag_hook.rs:10-15,100-108`): `check[SUBOPTIMAL_FALLBACK]: W_KV_MLA_BYPASS: --kv-quant {mode} bypassed on compressed MLA latent cache (keeping {store_dt} c_kv + k_rope) | fix: omit --kv-quant on MLA checkpoints or use dense bf16/f16`. `auto` resolves to `none` on MLA; explicit `tq-k4v2` / `tq-k3v2` is refused at load by `resolve_kv_at_load` via `KvModelTopology::allows_v2b()` (`"kv_quant: 2-bit value quantization (tq-k4v2/tq-k3v2) is unsupported on compressed MLA latent KV caches"`), while direct `KvCache::for_model` / `mla_append` calls without load-time resolution still refuse quantised/windowed MLA with `Error::Unsupported("mla_append: sliding-window and quantized MLA latent caches are not yet supported")` (other ineligible model geometries or store dtypes that reach the `supports_sealed` check are refused with `"sealed KV is unavailable for this model geometry or store dtype"`).
- **`GET /props` reports the resolved quantisation:** a top-level `"kv_quant"` field (`"none"` when unset, else `kv_quant_name` of the resolved concrete `quant`, after load-time policy and MLA auto-bypass: `none`, `q8`, `q4`, `tq4`, `tq-k8v4`, `tq-k4v2`, or `tq-k3v2`), set through `SharedScheduler::set_kv_quant` in `serve.rs` / `loader.rs`; `bench`'s local `engine.kv_quant` record is the resolved `kv_quant_name` (plus `+sparse(k=N)` when `--kv-sparse-top-k N` is set, in which case `--share` is refused).
- **Byte accounting (`kvcache/estimate.rs`, `kvcache/tq4/sealed.rs`, `serve/loader.rs`, `preflight/autotune.rs`):** for legacy TQ4, per-side row bytes use the SoA split-plane cost — `Tq4` = `(D/8)*4` (qs) `+ (D/64)*2` (f16 meta) = `34 B / 64 dims` (`4.25 bpw`), `TqK8V4` = `Q8` K `+` `Tq4` V — and the generic estimator bills `Q8` at the endpoints of its layer range via `KvCacheConfig::layer_quant`. For sealed modes (`sealed::estimate`), global slots bill fixed 16-row sinks + 80-row tail in 16-bit plus page-rounded packed `qs`, `meta`, and per-64-row `blk_mean` planes (`kv_row_bytes`: `D * bits / 8 + (D / 64) * 4` per side; `loader.rs` `kv_bytes_per_token_for_elems`: `(k_bits + v_bits + 1) / 16` B/elem), while model-defined SWA slots retain lossless 16-bit ring estimates. Allocation is page-rounded per backing plane; `bytes_per_token`, growth-overlap, checkpoint and `shrink_estimate` totals use the same model. Fused TQ4 and sealed attention have 0 dense-dequant transient; only boundary-protected Q8 layers under non-flash exact attention bill a dequant transient. `loader.rs`'s path estimate sizes `auto` via `solve_auto_kv`, sealed modes via `sealed_kv_residency_bytes`, and adds a draft model's own KV (`for_draft()`), while keeping `store_dt` for MLA.
- **Header-only autotune:** The raw `tq4_kv_bytes_per_token` field is populated for
  non-MLA inventories from attention element counts at `34 B / 64` elements.
  `model_kv_quant_cap` (`preflight/autotune/caps.rs`) assigns `KvQuantCap::SealedTq4 { supports_spec_verify: true }`
  to eligible sealed-KV architectures (`Standard`, `Qwen35Hybrid`, `MiniCpm5`, `Gemma4`,
  `MuseGlimmer`, `Inkling2`) with global attention layers and supported global head dim.
  The solver separately checks `arch_caps.kv_quant_cap` for inventories with a topology
  key and requires caller support. With MTP or an external draft requested, it
  requires `SealedTq4 { supports_spec_verify: true }` and at most 16 verify rows. See
  [header-only memory sizing](SERVE_TUNING.md#header-only-memory-sizing-api).

### Fast paged quantized attention

For head dimensions `D ∈ {64, 128, 256, 512}`, Fast GPU paged `Tq4` and `TqK8V4`
use paged split-K decode (`Prim::FastTq4FlashDecodePaged`,
`t1_tq4_flash_decode[_k8v4]_paged_d{64,128,256,512}_{f32,f16,bf16}` in
`flash_decode_tq4_t1.metal` with `ulong` `k_end = min(Offsets[b] + qi + 1, SeqLens[b])`
widening, followed by `t1_tq4_flash_decode_reduce_{dt}`) through 16 query rows
(`Tq <= 16`), with max absolute error against exact of `1e-4` (F32), `5e-3` (F16)
and `2.5e-2` (BF16). Both `seq_len` and `offset + Tq` obey the T1 logical endpoint
limit `u32::MAX - 1024` (`check_t1_logical_endpoint`). The reduce pass writes
canonical quiet NaNs (`t1_store_exact<QT>`). CPU evaluation of
`FastTq4FlashDecodePaged` refuses with `"FastTq4FlashDecode is GPU-only (ExecMode::Fast)"`.

For longer prefills (`Tq >= 17`) with `D ∈ {64, 128, 256, 512}`, gathering and
decoding to dense K/V (`kvcache/tq4/mod.rs::paged_attention_layer_tq4`) is
eligible only when the combined dense K+V planes (`2 * hkv * seq_len * D * dt.size()`)
for every sequence in the batch fit the `128 MiB` (`KV_PREFILL_SCRATCH`) prefill
budget (`paged_prefill_fits`). The path runs T1 dense flash attention
(`Array::try_fast_flash_attention`) in the rotated basis (rotating Q for `Tq4`,
leaving Q and dequantised Q8 K unrotated for `TqK8V4`) and applies the inverse V
rotation (`try_kv_tq4_rotate(..., is_v = true, inverse = true)`). Boundary Q8
uses gathered packed decode (`Array::try_fast_flash_attention_q8`) through 15
queries (`Tq <= 15`) and checks the same `128 MiB` dense prefill budget per
sequence for `Tq >= 16` without a rotation. Prefill follows the dense half-finite
bounds (`abs(got - ref) <= tol + tol * abs(ref)` with `3e-3` F32, `4e-3` F16,
`2e-2` BF16). Above the cap or for unsupported `D`, the corresponding exact
paged TQ4 (`try_kv_tq4_attention_paged`) or boundary Q8 (`try_kv_attention_with`, forwarding `attn`)
path is used. Under `ExecMode::Exact` or CPU with `AttnImpl::Flash` (`D <= 512`, else
`Error::Unsupported("paged_kv: --attn flash requires head_dim <= 512 (got {d})")`),
`paged_attention_layer_tq4` routes `Tq > 4` when every sequence fits the same `128 MiB`
(`paged_prefill_fits`) budget to decoded T2 flash prefill (`Array::try_flash_attention` in the
rotated basis + inverse V rotation, `T2FlashPrefillDecoded`, `0-ULP` GPU == CPU), falling back to
`try_kv_tq4_attention_paged` for `Tq <= 4` or above the cap; boundary Q8 layers forward `attn`
(`Exact` or `Flash`) directly to `Array::try_kv_attention_with(..., Some(KvQuant::Q8), attn)`.
