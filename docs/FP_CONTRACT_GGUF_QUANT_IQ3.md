# Floating-Point Contract: `IQ3_XXS` and `IQ3_S` GGUF Encoders

Companion to [FP_CONTRACT.md](FP_CONTRACT.md) ("GGUF quantisation (encoder)"),
[fp-contract/gguf-quantiser.md](fp-contract/gguf-quantiser.md),
[FP_CONTRACT_GGUF_QUANT_EXT.md](FP_CONTRACT_GGUF_QUANT_EXT.md),
[FP_CONTRACT_GGUF_QUANT_IQ4_Q2.md](FP_CONTRACT_GGUF_QUANT_IQ4_Q2.md), and [QUANTIZE.md](QUANTIZE.md).
Defines the deterministic per-row `reference::gguf_quant` encoders and `rustymetal::gguf_quantize`
tensor-mixing rules for `IQ3_XXS` and `IQ3_S` (both plain and `--imatrix` importance-weighted),
matching Homebrew `llama.cpp` 1.2.0 (`7b923e60a`) / `ggml` 1.3.0 (`libggml-base.1.3.0.dylib`,
AppleClang arm64) byte-for-byte.

All arithmetic runs exclusively through `reference::ops::ieee` (`add`, `sub`, `mul`, `div`, `fma`,
`sqrt`: plain IEEE-754 binary32, subnormals kept, as `llama.cpp` on the CPU) and `reference::fp`
(`f32_to_f16`). Row encoders reject non-finite inputs, non-finite or strictly negative importance
weights, non-multiple-of-256 row lengths, search overflow (`NaN` or empty neighbour selection), and
`f16` scale overflow. `-0.0` importance weights are accepted and produce identical bytes to `+0.0`.

---

## 1. D4-Lattice Codebooks and Neighbour Tables (`iq3xs_init_impl`)

Both formats derive lazy `OnceLock` lookup tables directly from the pinned decoder grids in
`reference::gguf::{IQ3XXS_GRID, IQ3S_GRID}` (zero duplicate tables):

- **`IQ3_XXS` (`N = 256`, `K = 2` distance tiers):** Each `u32` entry of `IQ3XXS_GRID` unpacks
  four bytes `g_j in {4, 12, 20, 28, 36, 44, 52, 62}` mapped to odd integer magnitudes
  `grid[i][j] = 2 * ((g_j - 4) / 8) + 1` in `{1, 3, 5, 7, 9, 11, 13, 15}` (encoding always operates
  on odd `{1..=15}`, not `62`).
- **`IQ3_S` (`N = 512`, `K = 3` distance tiers):** Each `u32` entry of `IQ3S_GRID` directly unpacks
  `grid[i][j] = ((entry >> (8 * j)) & 0xff) as u8` in `{1, 3, 5, 7, 9, 11, 13, 15}`.

For each table `(N, K)`:

1. **Direct map (`map: [i32; 4096]`):** Indexed by `key = c0 | (c1 << 3) | (c2 << 6) | (c3 << 9)`
   where `c_j = (grid[i][j] - 1) >> 1` in `0..=7`. On-grid keys store `map[key] = i as i32`
   (`>= 0`).
2. **Off-grid neighbour lists (`neighbours: Vec<u16>`):** For each key `k in 0..4096` not on the
   grid, let target `v[j] = 2 * ((k >> (3 * j)) & 7) + 1`. Compute squared Euclidean distance
   `d2(i) = sum_{j=0..4} (grid[i][j] - v[j])^2` for all `i in 0..N`, sort `(d2(i), i)` ascending,
   and keep all entries in the first `K` distinct `d2` tiers (`K = 2` for `IQ3_XXS`, `K = 3` for
   `IQ3_S`). Append `[count as u16, idx_0, idx_1, ...]` at offset `pos` in `neighbours` and store
   `map[k] = !(pos as i32)` (`< 0`, matching `-1 - pos`).
3. **Nearest neighbour search (`iq3_find_best_neighbour`):** Given slice `list = &[idx_0, ...]`
   (from `neighbours[pos + 1..pos + 1 + count]`), target `x4: [f32; 4]`, `sw4: [f32; 4]`, and
   `scale: f32`:
   - Start with `best_d = f32::MAX` (`0x7f7fffff`), `best_idx = None`.
   - For each `idx` in `list`:
     - For `j in 0..4`: `diff_j = fma(grid[idx][j] as f32, scale, -x4[j])`,
       `e_j = mul(mul(sw4[j], diff_j), diff_j)`.
     - Ordered sum `d = add(add(add(e0, e1), e2), e3)`.
     - Strict `<`: if `d < best_d`, set `best_d = d`, `best_idx = Some(idx)`.
   - If `best_idx` is `None` (all candidates overflowed to `+Inf` or `NaN`), fail closed with the
     scale-search overflow error.
   - Otherwise write `c[j] = (grid[best][j] - 1) >> 1` for `j in 0..4` and return `best`.

---

## 2. Per-Row Encoders (`QK = 256`)

Both `quantize_iq3_xxs` (`98` bytes / `256` weights) and `quantize_iq3_s` (`110` bytes / `256`
weights) call `prepare_weights` and `prepare` (`QK = 256`). For each `256`-weight super-block `b`
(`blk = &x[256 * b..256 * (b + 1)]`, optional `qw_blk = &qw[256 * b..256 * (b + 1)]`):

1. **`sigma2` (unfused, always computed):**
   - `sum_x2 = blk.iter().fold(0.0f32, |s, &v| add(s, mul(v, v)))`.
   - `sigma2 = mul(add(sum_x2, sum_x2), 1.0 / 256.0)` (`0.00390625`, exact power of two).
2. **Per 32-element sub-block `ib32 in 0..8` (`xb = &blk[32 * ib32..32 * (ib32 + 1)]`):**
   - **Weights:** If `qw_blk` is present,
     `w[j] = mul(qw_sub[j], sqrt(fma(xb[j], xb[j], sigma2)))` (fused `fma`); else
     `w[j] = mul(xb[j], xb[j])`. If any `w[j]` is `NaN` (e.g., `0.0 * sqrt(+Inf)`), fail closed
     with the scale-search overflow error. Compute `sw[j] = sqrt(w[j])`.
   - **Signs and magnitudes (`l in 0..4` groups of `8`):**
     - `IQ3_XXS`: For `j in 0..8`, if `xb[8*l + j] < 0.0`, set `ax[8*l + j] = -xb[8*l + j]`,
       set bit `j` in `signs`, and increment `parity`; else `ax[8*l + j] = xb[8*l + j]`. If
       `parity` is odd, pick `best_j in 0..8` minimizing `mul(xb[k], mul(w[k], xb[k]))` under
       strict `<` (starting from `j = 0`), negate `ax[8*l + best_j]`, and flip `signs ^= 1 << best_j`.
       Store `s7[l] = signs & 0x7f`.
     - `IQ3_S`: For `j in 0..8`, if `xb[8*l + j] < 0.0`, set `ax[8*l + j] = -xb[8*l + j]` and
       set bit `j` in `signs[l]`; else `ax[8*l + j] = xb[8*l + j]`. No parity flip.
   - **Zero sub-block cutoff:** Let `max = ax[0]`; for `j in 1..32`, if `!(max > ax[j])`,
     `max = ax[j]`.
     - `IQ3_XXS`: If `max < 1e-8f32` (`0x322bcc77`), set `scales[ib32] = 0.0`, advance to the next
       sub-block (leaving `qs[8*ib32..8*ib32+8] = 0` and `aux32[ib32] = 0`).
     - `IQ3_S`: If `max == 0.0`, set `scales[ib32] = 0.0` and `continue` (matching `libggml-base`
       `quantize_iq3_s`: `qs` and `signs` write cursors do not advance on skipped zero sub-blocks).
   - **Scale search (`delta = 0.2f32 = 0x3e4ccccd`):**
     - Initialize `best = 0.0f32`, `scale = div(max, 15.0)`, `best_l = [0u8; 32]`, and
       `best_in_grid = [1u8; 8]` (`IQ3_XXS`) or `[0u8; 8]` (`IQ3_S`).
     - Loop `is in -15..=15` (`IQ3_XXS`) or `-9..=9` (`IQ3_S`):
       - `id = div(fma(is as f32, 0.2, 15.0), max)`, `d_cand = div(1.0, id)`.
       - For each 4-element group `g in 0..8`:
         - `c[j] = nearest_int(mul(fma(ax4[j], id, -1.0), 0.5)).clamp(0, 7) as u8`.
         - `key = c[0] | (c[1] << 3) | (c[2] << 6) | (c[3] << 9)`.
         - If `map[key] < 0`, set `in_grid[g] = 0` and call `iq3_find_best_neighbour` with `d_cand`
           to overwrite `c[0..4]`; else `in_grid[g] = 1`.
       - Accumulate in index order `j in 0..32` (unfused, `q = (2 * l[j] + 1) as f32`):
         `suml2 = add(suml2, mul(mul(w[j], q), q))`,
         `sumlx = add(sumlx, mul(mul(w[j], ax[j]), q))`.
       - Fail closed if `suml2.is_nan() || sumlx.is_nan()`.
       - Accept iff `suml2 > 0.0 && mul(sumlx, sumlx) > mul(best, suml2)`:
         `scale = div(sumlx, suml2)`, `best = mul(sumlx, scale)`, copy `l -> best_l` and
         `in_grid -> best_in_grid`.
   - **Post-search refinement (`n_not_in_grid > 0 && scale > 0.0`):**
     - `id = div(1.0, scale)`.
     - For `g in 0..8`:
       - `IQ3_XXS` skips groups with `best_in_grid[g] != 0`; `IQ3_S` re-quantizes all `8` groups.
       - Compute `c[j] = nearest_int(mul(fma(ax4[j], id, -1.0), 0.5)).clamp(0, 7) as u8`, look up
         `map[key]`, call `iq3_find_best_neighbour` with `scale` when `< 0`, and write `best_l[4*g..4*g+4]`.
     - Recompute unfused ordered `suml2`/`sumlx` over `j in 0..32`; fail closed if `NaN`; if
       `suml2 > 0.0`, set `scale = div(sumlx, suml2)`.
   - **Negative scale flip:** If `scale < 0.0`, invert signs (`s7[l] = (!s7[l]) & 0x7f` for
     `IQ3_XXS`; `signs[l] = !signs[l]` for `IQ3_S`) and set `scale = -scale`.
   - **Sub-block code emission:** For each group `g in 0..8`, look up `idx = map[key] as usize`:
     - `IQ3_XXS`: `qs[8*ib32 + g] = idx as u8`;
       `aux32[ib32] = s7[0] | (s7[1] << 7) | (s7[2] << 14) | (s7[3] << 21)`.
     - `IQ3_S`: `qs[qs_off + g] = (idx & 0xff) as u8`, `qh[ib32] |= (((idx >> 8) & 1) as u8) << g`,
       copy `signs[0..4]` into `signs_buf[signs_off..signs_off + 4]`, then advance `qs_off += 8`,
       `signs_off += 4`.
   - Record `scales[ib32] = scale`; update `if !(max_scale > scale) { max_scale = scale; }`.
3. **Super-block scale coding and packing:**
   - If `max_scale == 0.0`:
     - `IQ3_XXS`: emit `[0u8; 98]`.
     - `IQ3_S`: leave `d = 0` and `scales_bytes = [0; 4]` (zeroed header/scales; `110` bytes).
   - Else:
     - `d = div(max_scale, 31.0)`, `id = div(1.0, d)`.
     - For `ib32 in 0..8`:
       `ls[ib32] = nearest_int(mul(fma(scales[ib32], id, -1.0), 0.5)).clamp(0, 15)`.
     - **`IQ3_XXS` (`98` bytes):** `d16 = scale16(mul(d, 1.0125f32))` (`0x3f81999a`),
       `aux32[ib32] |= (ls[ib32] as u32) << 28`; emit `d16` (`2` LE B), `qs[64]`, `aux32[8]` (`32` LE B).
     - **`IQ3_S` (`110` bytes):** `d16 = scale16(mul(d, 1.033f32))` (`0x3f843958`),
       `scales_bytes[j] = (ls[2*j] as u8) | ((ls[2*j + 1] as u8) << 4)` for `j in 0..4`; emit
       `d16` (`2` LE B), `qs[64]`, `qh[8]`, `signs[32]`, `scales_bytes[4]`.

---

## 3. `llama-quantize` File Types, Fallbacks, and Tensor-Mixing Rules

| `QuantType` | CLI names | `general.file_type` | Base `GgmlType` | `--imatrix` | Non-256 fallback (`K % 32 == 0`) |
|---|---|---:|---|---|---|
| `IQ3S` / `IQ3SPure` | `iq3_s` / `iq3_s_pure` | `26` | `IQ3_S` | Optional (`uses_imatrix = true`) | `IQ4_NL` (`F16` if `K % 32 != 0`) |
| `IQ3XXS` / `IQ3XXSPure` | `iq3_xxs` / `iq3_xxs_pure` | `23` | `IQ3_XXS` | **Required** (`uses_imatrix = true`) | `IQ4_NL` (`F16` if `K % 32 != 0`) |

### Tensor-Mixing Rules (Non-Pure `IQ3S` and `IQ3XXS`)

Both `IQ3S` and `IQ3XXS` are K-mixes (`QuantType::is_k_mix() == true`), requiring
`{arch}.block_count > 0` and an architecture in `K_MIX_ARCHS`, and applying Inkling 2 `Q8_0`
promotion (`attn_sink_proj.weight`, `attn_k_conv_proj.weight`, `attn_v_conv_proj.weight`).

1. **`IQ3S` (`MOSTLY_IQ3_S`, `ftype = 26` — 100% whole-file byte-identical to `llama-quantize IQ3_S`):**
   - `Output` or tied `TokenEmbd`: `Q6_K` (`Q8_0` if `K % 256 != 0`).
   - `n_expert == 8`: `AttnK` / `AttnV` -> `Q8_0`, `AttnOut` -> `Q5_K`.
   - `n_expert != 8`: `AttnV` -> `Q5_K` if `is_70b` else `Q4_K` when `n_gqa >= 4` (else `IQ3_S`).
   - All other quantisable tensors stay `IQ3_S`.
2. **`IQ3XXS` (`MOSTLY_IQ3_XXS`, `ftype = 23` — requires `--imatrix`):**
   - `Output` or tied `TokenEmbd`: `Q5_K` (`Q8_0` if `K % 256 != 0`).
   - Untied `TokenEmbd`: `IQ3_S`.
   - `n_expert == 8`: `AttnK` / `AttnV` -> `Q8_0`, `AttnOut` -> `Q5_K`.
   - `n_expert != 8`:
     - `AttnV`: `Q5_K` if `is_70b` else `Q4_K` when `n_gqa >= 4` (else `IQ3_XXS`).
     - `AttnOut`: `IQ3_S`.
     - `AttnQ` / `AttnK`: kept at `IQ3_XXS` in Slice 1 (upstream `llama-quantize IQ3_XXS` maps
       `AttnQ`/`AttnK` to `IQ2_S`, which is deferred to Slice 2+; keeping `IQ3_XXS` gives strictly
       better KLD/PPL with zero `IQ2_S` dependency). `iq3_xxs_pure` is 100% whole-file
       byte-identical to `llama-quantize --pure ... IQ3_XXS`.

---

## 4. Pinned Failure Strings & Numerical Tolerances

- **Encoder validation (`prepare` / `prepare_weights`):**
  `"iq3_xxs: row of {n} values is not a multiple of 256"`,
  `"iq3_xxs: value {v} at index {i} is not finite"`,
  `"iq3_xxs: {w} weights for {n} values"`,
  `"iq3_xxs: weight {v} at index {i} is not finite"`,
  `"iq3_xxs: weight {v} at index {i} is negative"` (and `iq3_s:` equivalent).
- **Scale overflow (`scale16` / search):**
  `"iq3_xxs: block {b}: d {v:e} is not representable in f16 (input too large)"`,
  `"iq3_xxs: block {b}: the scale search overflowed (input too large)"` (and `iq3_s:` equivalent).
- **Missing `--imatrix` (`PlanOverrides::validate_imatrix` in `plan.rs`):**
  `"IQ3_XXS requires an importance matrix (--imatrix), matching the reference quantiser"` (enforced
  upfront before opening the input file for both `IQ3XXS` and `IQ3XXSPure`, including `--ple-only`
  runs).
- **Override `K % 256 != 0` (`gguf_write.rs`):**
  `"GGUF tensor {name:?}: row length {k} is not a multiple of the IQ3_S block size 256"` (and `IQ3_XXS`).
- **Tolerances:** T0 encoder `0-ULP` deterministic across runs/threads/3-D MoE slabs and
  byte-identical to `libggml-base.1.3.0.dylib`; T2 Exact `0-ULP` `GPU == CPU == dequant_f32`;
  T1 Fast `0-ULP` repeat (`abs <= 1e-2, rel <= 5e-3` F32/F16; `abs <= 3e-2, rel <= 2.5e-2` BF16).
