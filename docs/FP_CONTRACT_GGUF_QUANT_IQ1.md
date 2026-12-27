# Floating-Point Contract: `IQ1_S` and `IQ1_M` GGUF Encoders

Companion to [FP_CONTRACT.md](FP_CONTRACT.md) ("GGUF quantisation (encoder)"),
[fp-contract/gguf-quantiser.md](fp-contract/gguf-quantiser.md),
[FP_CONTRACT_GGUF_QUANT_EXT.md](FP_CONTRACT_GGUF_QUANT_EXT.md),
[FP_CONTRACT_GGUF_QUANT_IQ4_Q2.md](FP_CONTRACT_GGUF_QUANT_IQ4_Q2.md),
[FP_CONTRACT_GGUF_QUANT_IQ3.md](FP_CONTRACT_GGUF_QUANT_IQ3.md),
[FP_CONTRACT_GGUF_QUANT_IQ2.md](FP_CONTRACT_GGUF_QUANT_IQ2.md), and [QUANTIZE.md](QUANTIZE.md).
Defines the deterministic per-row `reference::gguf_quant` encoders and `rustymetal::gguf_quantize`
tensor-mixing rules for `IQ1_S` and `IQ1_M`, matching Homebrew `llama.cpp` 1.2.0 (`7b923e60a`) /
`ggml` 1.3.0 (`libggml-base.1.3.0.dylib`, AppleClang arm64) byte-for-byte.

All arithmetic runs exclusively through `reference::ops::ieee` (`add`, `sub`, `mul`, `div`, `fma`,
`sqrt`: plain IEEE-754 binary32, subnormals kept, as `llama.cpp` on the CPU) and `reference::fp`
(`f32_to_f16`). Row encoders reject non-finite inputs, non-finite or strictly negative importance
weights, non-multiple-of-256 row lengths, missing per-tensor weights (`iq1_s` only), search
overflow (`NaN` or empty neighbour selection), and `f16` scale overflow. `-0.0` importance weights
are accepted and produce identical bytes to `+0.0`.

---

## 1. E8-Lattice Codebook and Neighbour Table (`iq2xs_init_impl` + `iq1_find_best_neighbour2`)

Both `IQ1_S` and `IQ1_M` share one lazy `OnceLock` `Iq2Tables` instance derived directly from
`reference::gguf::IQ1S_GRID` (`2048` entries, zero duplicate tables):

1. **Grid unpacking (`N = 2048`, `K = 3` distance tiers):** Each `u16` entry `w` of `IQ1S_GRID`
   packs eight 2-bit codes `c_j = ((w >> (2 * j)) & 3) as u8` in `{0, 1, 2}` (representing ternary
   values `{-1, 0, +1}`). Stored odd grid coordinates are `grid[i][j] = 2 * c_j + 1` in `{1, 3, 5}`,
   and `Iq2Tables::from_codes(codes, 3)` builds the direct `map: Vec<i32>` (length `0xaaaa + 1`)
   and off-grid `neighbours: Vec<u16>` keeping the first `3` distinct squared-Euclidean-distance
   tiers for every off-grid base-3 key (`3^8 = 6561` reachable keys).
2. **Delta lookup tables:**
   - `DELTA_POS = [-0.875f32, 0.125f32, 1.125f32]` (`delta = +0.125`, `0xbf600000`, `0x3e000000`, `0x3f900000`)
   - `DELTA_NEG = [-1.125f32, -0.125f32, 0.875f32]` (`delta = -0.125`, `0xbf900000`, `0xbe000000`, `0x3f600000`)
3. **Nearest neighbour search (`iq1_find_best_neighbour2`):** Given `list = &neighbours[pos + 1..pos + 1 + count]`,
   target `x8: [f32; 8]`, `w8: [f32; 8]` (importance weights `w`, not `sqrt(w)`), `scale: f32`, and
   `delta_vals: &[f32; 3]`:
   - Start with `best_d = f32::MAX` (`0x7f7fffff`), `best_idx = None`.
   - For each `idx` in `list`:
     - Accumulate `d = 0.0f32`; for `j in 0..8`:
       `q = delta_vals[((grid[idx][j] - 1) >> 1) as usize]`,
       `diff = fma(scale, q, -x8[j])`,
       `d = fma(mul(w8[j], diff), diff, d)` (fused `fnmsub` + `fmul` + `fmadd`).
     - Strict `<`: if `d < best_d`, set `best_d = d`, `best_idx = Some(idx)`.
   - If `best_idx` is `None` (all candidates overflowed to `+Inf` or `NaN`), fail closed with the
     scale-search overflow error (never scanning out-of-bounds `x`).
   - Otherwise write `out[j] = (grid[best][j] - 1) >> 1` for `j in 0..8` and return `best`.

---

## 2. Per-Row Encoders (`QK = 256`)

Both encoders call `prepare_weights` and `prepare` (`QK = 256`). `quantize_iq1_s` (`50` B / `256`)
fails closed with `"iq1_s: importance weights are required"` when `weights` is `None` (avoiding
`libggml-base`'s `GGML_ASSERT(quant_weights)` `SIGABRT`). `quantize_iq1_m` (`56` B / `256`) accepts
both `None` (`w[j] = mul(xb[j], xb[j])`) and `Some`.

`gguf_quant::quantize` dispatches all 26 `GgufFormat` variants exhaustively with no catch-all arm.

For each `256`-weight super-block `b` (`blk = &x[256 * b..256 * (b + 1)]`):

1. **`sum_x2` and `sigma2` (unfused sum of squares, `2x` factor):**
   `sum_x2 = blk.iter().fold(0.0f32, |s, &v| add(s, mul(v, v)))`,
   `sigma2 = mul(add(sum_x2, sum_x2), 1.0 / 256.0)` (`0x3b800000`).
2. **`IQ1_S` (`8` sub-blocks of `32` weights, `ib32 in 0..8`):**
   - Weights: `w[j] = mul(qw_sub[j], sqrt(fma(xb[j], xb[j], sigma2)))`; fail closed on `NaN`.
   - Zero cutoff: `max = max_{j in 0..32} |xb[j]|`; if `max < 1e-12f32` (`0x2b8cbccc`), set
     `scales[ib32] = 0.0`, `deltas[ib32] = 1`, leave `qs[4*ib32..+4]` / `qh[ib32]` zero, and continue.
   - Deterministic sort of `(xb[j], j)` (`j in 0..32`) ascending by `xb[j]` via 3-way
     Bentley-McIlroy quicksort (`med3(0, n/2, n-1)`, insertion-sort cutoff `n < 8`, bounded
     partial insertion sort with `limit = (n >> 2) + 1` when `swap_cnt == 0`, matching Darwin
     `libsystem_c` `qsort` + `_iq1_sort_helper` tie ordering across all hosts).
   - Prefix sums `sum_w[0..=32]` (`add(sum_w[k], w[idx])`) and `sum_wx[0..=32]`
     (`fma(w[idx], xb[idx], sum_wx[k])`); fail closed if `sum_w[32]` or `sum_wx[32]` is `NaN`.
   - 2-D split search over `i1 in 0..=32`, `i2 in i1..=32`, initializing `best = -f32::MAX`
     (`0xff7fffff`). For each `(i1, i2)`:
     - `wx_mid = sub(sum_wx[i2], sum_wx[i1])`, `wx_hi = sub(sum_wx[32], sum_wx[i2])`,
       `w_mid = sub(sum_w[i2], sum_w[i1])`, `w_hi = sub(sum_w[32], sum_w[i2])`,
       `w1_p = mul(sum_w[i1], -0.875)`, `w1_m = mul(sum_w[i1], -1.125)`.
     - Candidate `delta = +1`:
       `sumlx = fma(wx_hi, 1.125, fma(sum_wx[i1], -0.875, mul(wx_mid, 0.125)))`,
       `suml2 = fma(mul(w_hi, 1.125), 1.125, fma(w1_p, -0.875, mul(mul(w_mid, 0.125), 0.125)))`.
     - Candidate `delta = -1`:
       `sumlx = fma(wx_hi, 0.875, fma(sum_wx[i1], -1.125, mul(wx_mid, -0.125)))`,
       `suml2 = fma(mul(w_hi, 0.875), 0.875, fma(w1_m, -1.125, mul(mul(w_mid, -0.125), -0.125)))`.
     - Fail closed on `NaN`; accept iff `suml2 > 0.0 && mul(sumlx, sumlx) > mul(best, suml2)`:
       `scale = div(sumlx, suml2)`, `best = mul(sumlx, scale)`.
   - If no candidate was accepted (all-zero weights), leave `scales[ib32] = 0.0`, `deltas[ib32] = 1`,
     `qs`/`qh` zero, and continue.
   - Assign `l[idx] = 0` (`k < i1`), `1` (`i1 <= k < i2`), `2` (`k >= i2`). If `scale < 0.0`,
     invert `l[j] = 2 - l[j]`, `scale = -scale`, `best_delta = -best_delta`.
   - Look up all `4` groups of `8` in `Iq2Tables`; any off-grid group calls `iq1_find_best_neighbour2`.
     If any group was off-grid, recompute `sumlx = fma(mul(w, q), xb, sumlx)` and
     `suml2 = fma(mul(w, q), q, suml2)` over all `32` elements; fail closed on `NaN`; update
     `scale = div(sumlx, suml2)` iff `suml2 > 0.0 && sumlx > 0.0`.
   - Pack low 8 bits into `qs[4*ib32 + g]` and high 3 bits into `qh[ib32] |= ((idx >> 8) & 7) << (3 * g)`.
   - Super-block packing: if `max_scale != 0.0`, compute `d = div(max_scale, 15.0)`,
     `d16 = scale16(mul(d, 1.125f32))` (`1.125 = 1 + IQ1S_DELTA`), `id = div(1.0, d)` (un-multiplied `d`),
     `ls = nearest_int(mul(fma(id, scales[ib32], -1.0), 0.5)).clamp(0, 7)`, and
     `qh[ib32] |= (ls | if deltas[ib32] == -1 { 8 } else { 0 }) << 12`. Emit `d16` (`2` LE B),
     `qs[32]`, and `qh[8]` (`16` LE B) = `50` bytes.
3. **`IQ1_M` (`16` sub-blocks of `16` weights, `ib16 in 0..16`):**
   - Weights: with `qw`, `mul(qw_sub[j], sqrt(fma(xb[j], xb[j], sigma2)))`; without `qw` (`None`),
     `mul(xb[j], xb[j])`. Fail closed on `NaN`.
   - Zero cutoff: `max = max_{j in 0..16} |xb[j]|`; if `max < 1e-7f32` (`0x33d6bf95`), set
     `scales[ib16] = 0.0`, `deltas[ib16] = 0`, leave `qs`/`qh` zero, and continue.
   - Deterministic sort of `(xb[j], j)` (`j in 0..16`) ascending by `xb[j]`.
   - Split-group prefix sums `sum_wx[2][17]` and `sum_w[2][17]` partitioning `idx < 8` (group `0`)
     vs `idx >= 8` (group `1`).
   - 2-D split search over `i1 in 0..=16`, `i2 in i1..=16`, evaluating all `4` delta combinations
     `m in 0..4` (`(g0, g1)` signs: `0=(+,+)`, `1=(+,-)`, `2=(-,+)`, `3=(-,-)`):
     - Per group `g in 0..2`, with `s_wx = add(sum_wx[g][i1], sum_wx[g][i2])`:
       `lx_p = fma(twx[g], 1.125, -s_wx)`, `lx_m = fma(twx[g], 0.875, -s_wx)`,
       `l2_p = fma(w2, -1.25, fma(mul(tw[g], 1.125), 1.125, mul(w1, 0.75)))`,
       `l2_m = fma(w2, -0.75, fma(mul(tw[g], 0.875), 0.875, mul(w1, 1.25)))`.
     - Combine `m=0: (p0+p1)`, `m=1: (p0+m1)`, `m=2: (p1+m0)`, `m=3: (m1+m0)`; accept under strict
       `l2 > 0.0 && mul(lx, lx) > mul(best, l2)`.
   - Assign `l[0..16]`; if `scale < 0.0`, invert `l[j] = 2 - l[j]`, `scale = -scale`,
     `best_delta ^= 3`. Look up both 8-element groups (`g=0` uses `DELTA_POS` iff `best_delta < 2`,
     `g=1` uses `DELTA_POS` iff `best_delta & 1 == 0`); if either was off-grid, refine `scale`
     over all `16` elements (`suml2 > 0.0 && sumlx > 0.0`).
   - Pack `qs[2*ib16 + g] = (idx & 0xff) as u8`,
     `qh[ib16] = ((idx0 >> 8) as u8) | (((idx1 >> 4) & 0xf0) as u8)`.
   - Super-block packing and global `d` refinement: if `max_scale != 0.0`, let `d = div(max_scale, 15.0)`,
     `id = div(1.0, d)`. For `ib16 in 0..16`: compute 3-bit `ls` (`0..=7`), pack into
     `sc16[ib16 / 4] |= ls << (3 * (ib16 % 4))`, OR `QH_DELTA_FLAGS[deltas[ib16]]`
     (`[0x00, 0x80, 0x08, 0x88]`) into `qh[ib16]`, recompute `w[0..16]`, and accumulate global
     `sumqx = fma(mul(w, q_scaled), xb, sumqx)` and `sumq2 = fma(mul(w, q_scaled), q_scaled, sumq2)`
     with `q_scaled = mul(dv[c], (2 * ls + 1) as f32)`. Fail closed on `NaN`; let
     `d_final = if sumq2 > 0.0 { div(sumqx, sumq2) } else { d }`; compute
     `d16 = scale16(mul(d_final, 1.1125f32))` (`0x3f8e6666`), and pack its 4 nibbles into the top
     4 bits of `sc16[0..4]`. Emit `qs[32]`, `qh[16]`, `sc16[4]` (`8` LE B) = `56` bytes.

---

## 3. `llama-quantize` File Types, Fallbacks, and Tensor-Mixing Rules

| `QuantType` | CLI names | `general.file_type` | Default `GgmlType` | `--imatrix` | Non-256 fallback (`K % 32 == 0`) |
|---|---|---:|---|---|---|
| `IQ1S` / `IQ1SPure` | `iq1_s` / `iq1_s_pure` | `24` | `IQ1_S` | **Required** | `IQ4_NL` (`F16` if `K % 32 != 0`) |
| `IQ1M` / `IQ1MPure` | `iq1_m` / `iq1_m_pure` | `31` | `IQ1_M` | **Required** | `IQ4_NL` (`F16` if `K % 32 != 0`) |

### Tensor-Mixing Rules (Non-Pure `IQ1S` and `IQ1M`)

Both non-pure `IQ1_*` modes are K-mixes (`QuantType::is_k_mix() == true`), requiring
`{arch}.block_count > 0` and an architecture in `K_MIX_ARCHS`, and applying Inkling 2 `Q8_0`
promotion:

1. **`Output` or tied `TokenEmbd`:** `Q5_K` (`Q8_0` if `K % 256 != 0`).
2. **Untied `TokenEmbd`:** `Q2_K`.
3. **`n_expert == 8`:** `AttnK` / `AttnV` -> **`Q4_K`** (not `Q8_0`), `AttnOut` -> `Q5_K`.
4. **`n_expert != 8` (`is_70b` ignored on `IQ1_*`):**
   - `AttnV`: `Q4_K` if `n_gqa >= 4 || n_expert >= 4`, else `Q2_K`.
   - `AttnOut`: **`IQ2_XXS`**.
5. **`FfnDown` (all `n_expert`, including `n_expert == 8`):** raw counter `i_ffn_down < n_layer / 8`
   (not `get_layer_info` or `use_more_bits`): `Q2_K`, else default (`IQ1_S` / `IQ1_M`).
6. **Pre-write per-tensor missing-weight guard:** Before `ReplacingFile::create(output)`, any
   quantised tensor whose planned `GgmlType` is `IQ1_S` (alongside `IQ2_XXS` / `IQ2_XS`, including
   `AttnOut` promoted to `IQ2_XXS` under non-pure `IQ1_M` when `n_expert != 8`) without per-tensor
   importance weights fails closed with `"tensor {:?}: {name}: importance weights are required"`
   (leaving zero `.rxq-*.partial` and pre-existing outputs untouched). Tensors encoded as `IQ1_M`
   accept missing per-tensor weights (`None`), matching `libggml-base`.

---

## 4. Pinned Failure Strings & Numerical Tolerances

- **Encoder validation (`name in {iq1_s, iq1_m}`):**
  `"{name}: row of {n} values is not a multiple of 256"`,
  `"{name}: value {v} at index {i} is not finite"`,
  `"{name}: {w} weights for {n} values"`,
  `"{name}: weight {v} at index {i} is not finite"`,
  `"{name}: weight {v} at index {i} is negative"`.
- **Missing per-tensor weights (`iq1_s`):**
  `"iq1_s: importance weights are required"` (and driver
  `"tensor {:?}: iq1_s: importance weights are required"`).
- **Scale overflow (`scale16` / search):**
  `"{name}: block {b}: d {v:e} is not representable in f16 (input too large)"`,
  `"{name}: block {b}: the scale search overflowed (input too large)"`.
- **Missing `--imatrix` (`PlanOverrides::validate_imatrix`, upfront incl. `--ple-only`):**
  `"{LABEL} requires an importance matrix (--imatrix), matching the reference quantiser"`
  (`LABEL in {IQ1_S, IQ1_M}`).
- **Override `K % 256 != 0` (`gguf_write.rs`):**
  `"GGUF tensor {name:?}: row length {k} is not a multiple of the {TY} block size 256"`.
- **Tolerances:** T0 encoder `0-ULP` deterministic across runs/`--threads`/3-D MoE slabs, 0 diff
  blocks vs `libggml-base.1.3.0.dylib` (pinned FNV-1a), whole-file byte-identical vs
  `llama-quantize` 1.2.0; T2 Exact `0-ULP` `GPU == CPU == dequant_f32`; T1 Fast `0-ULP` repeat
  (`abs <= 1e-2, rel <= 5e-3` F32/F16, `1.5e-2` at `K = 512`; `abs <= 3e-2, rel <= 2.5e-2` BF16).
