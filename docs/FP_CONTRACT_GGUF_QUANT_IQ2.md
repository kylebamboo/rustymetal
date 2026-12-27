# Floating-Point Contract: `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, and `IQ2_M` GGUF Encoders

Companion to [FP_CONTRACT.md](FP_CONTRACT.md) ("GGUF quantisation (encoder)"),
[fp-contract/gguf-quantiser.md](fp-contract/gguf-quantiser.md),
[FP_CONTRACT_GGUF_QUANT_EXT.md](FP_CONTRACT_GGUF_QUANT_EXT.md),
[FP_CONTRACT_GGUF_QUANT_IQ4_Q2.md](FP_CONTRACT_GGUF_QUANT_IQ4_Q2.md),
[FP_CONTRACT_GGUF_QUANT_IQ3.md](FP_CONTRACT_GGUF_QUANT_IQ3.md), and [QUANTIZE.md](QUANTIZE.md).
Defines the deterministic per-row `reference::gguf_quant` encoders and `rustymetal::gguf_quantize`
tensor-mixing rules for `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, and `IQ2_M`, matching Homebrew `llama.cpp`
1.2.0 (`7b923e60a`) / `ggml` 1.3.0 (`libggml-base.1.3.0.dylib`, AppleClang arm64) byte-for-byte.

All arithmetic runs exclusively through `reference::ops::ieee` (`add`, `sub`, `mul`, `div`, `fma`,
`sqrt`: plain IEEE-754 binary32, subnormals kept, as `llama.cpp` on the CPU) and `reference::fp`
(`f32_to_f16`). Row encoders reject non-finite inputs, non-finite or strictly negative importance
weights, non-multiple-of-256 row lengths, missing per-tensor weights (`iq2_xxs` / `iq2_xs`), search
overflow (`NaN` or empty neighbour selection), and `f16` scale overflow. `-0.0` importance weights
are accepted and produce identical bytes to `+0.0`.

---

## 1. E8-Lattice Codebooks and Neighbour Tables (`iq2xs_init_impl`)

All three formats derive lazy `OnceLock` lookup tables directly from the pinned decoder grids in
`reference::gguf::{IQ2XXS_GRID, IQ2XS_GRID, IQ2S_GRID}` (zero duplicate tables):

- **`IQ2_XXS` (`N = 256`, `K = 2` distance tiers):** Each `u64` entry of `IQ2XXS_GRID` unpacks
  eight bytes `b_j in {0x08, 0x19, 0x2b}` mapped to codes `c_j = b_j >> 4` in `{0, 1, 2}` and odd
  integer magnitudes `grid[i][j] = 2 * c_j + 1` in `{1, 3, 5}`.
- **`IQ2_XS` (`N = 512`, `K = 2` distance tiers):** Derived identically from `IQ2XS_GRID`.
- **`IQ2_S` (`N = 1024`, `K = 1` distance tier):** Derived identically from `IQ2S_GRID`.

For each table `(N, K)`:

1. **Direct map (`map: Vec<i32>`, length `43691 = 0xaaaa + 1`):** Indexed by 16-bit 2-bit-lane key
   `key = sum_{j=0..8} (c_j << (2 * j))` where `c_j in {0, 1, 2}` (`3^8 = 6561` reachable keys in
   `0..=0xaaaa`). On-grid keys store `map[key] = i as i32` (`>= 0`).
2. **Off-grid neighbour lists (`neighbours: Vec<u16>`):** For each of the `6561` valid keys
   (`c in {0, 1, 2}^8`) not on the grid, let target `v[j] = 2 * c[j] + 1`. Compute squared Euclidean
   distance `d2(i) = sum_{j=0..8} (grid[i][j] - v[j])^2` for all `i in 0..N`, sort `(d2(i), i)`
   ascending (`_iq2_compare_func`), and keep all entries in the first `K` distinct `d2` tiers
   (`K = 2` for `IQ2_XXS` / `IQ2_XS`, `K = 1` for `IQ2_S`). Append `[count as u16, idx_0, ...]` at
   offset `pos` in `neighbours` and store `map[key] = !(pos as i32)` (`< 0`, matching `-1 - pos`).
3. **Nearest neighbour search (`iq2_find_best_neighbour`):** Given `list = &neighbours[pos + 1..pos + 1 + count]`,
   target `x8: [f32; 8]`, `sw8: [f32; 8]`, and `scale: f32`:
   - Start with `best_d = f32::MAX` (`0x7f7fffff`), `best_idx = None`.
   - For each `idx` in `list`:
     - Accumulate `d = 0.0f32`; for `j in 0..8`:
       `diff = fma(scale, grid[idx][j] as f32, -x8[j])`,
       `d = fma(mul(sw8[j], diff), diff, d)` (fused `fnmsub` + `fmul` + `fmadd`, matching
       `libggml-base` `_iq2_find_best_neighbour`).
     - Strict `<`: if `d < best_d`, set `best_d = d`, `best_idx = Some(idx)`.
   - If `best_idx` is `None` (all candidates overflowed to `+Inf` or `NaN`), fail closed with the
     scale-search overflow error.
   - Otherwise write `out[j] = (grid[best][j] - 1) >> 1` for `j in 0..8` and return `best`.

---

## 2. Per-Row Encoders (`QK = 256`)

All three encoders call `prepare_weights` and `prepare` (`QK = 256`). `quantize_iq2_xxs` (`66` B /
`256`) and `quantize_iq2_xs` (`74` B / `256`) fail closed with `"{name}: importance weights are required"`
when `weights` is `None` (avoiding `libggml-base`'s `GGML_ASSERT(quant_weights)` `SIGABRT`).
`quantize_iq2_s` (`82` B / `256`) accepts both `None` (`quantize_row_iq2_s_ref`) and `Some`.

For each `256`-weight super-block `b` (`blk = &x[256 * b..256 * (b + 1)]`):

1. **`sum_x2` and `sigma2` (unfused sum of squares):**
   - `sum_x2 = blk.iter().fold(0.0f32, |s, &v| add(s, mul(v, v)))`.
   - `IQ2_XXS` / `IQ2_XS`: `sigma2 = mul(sum_x2, 1.0 / 256.0)` (`0x3b800000`, no `2x` factor).
   - `IQ2_S`: `sigma2 = mul(add(sum_x2, sum_x2), 1.0 / 256.0)` (`2x` factor).
2. **`IQ2_XXS` (`8` sub-blocks of `32` weights, `ib32 in 0..8`):**
   - Weights: `w[j] = mul(qw_sub[j], sqrt(fma(xb[j], xb[j], sigma2)))`; fail closed if any `w[j]` is
     `NaN`; `sw[j] = sqrt(w[j])`.
   - Signs & magnitudes (`4` groups of `8`): 7-bit even parity identical to `IQ3_XXS` (odd parity
     flips `best_j in 0..8` minimizing `mul(xb[k], mul(w[k], xb[k]))` under strict `<`, negating
     `ax` and toggling `signs`; store `s7[l] = signs & 0x7f`).
   - Zero cutoff: `max = max_of_32(&ax)`; if `max < 1e-15f32` (`0x26901d7d`), set `scales[ib32] = 0.0`
     and continue.
   - Initial scale via `make_qp_or_zero::<32>(&ax, &w, 4, &mut best_l)` (`weighted.rs`) returning
     `0.0` when `suml2 <= 0.0` (fail closed on `NaN`). Let `max_est = mul(d_qp, 3.0)`. If
     `!(max_est > 0.0)` (zero or negative; fail closed on `NaN`), set `scales[ib32] = 0.0` and
     continue.
   - Scale search: initialize `scale = d_qp`, `best = 0.0f32`. For `is in -6..=6`:
     - `id = div(fma(is as f32, 0.1, 5.0), max_est)`, `d_cand = div(1.0, id)`.
     - Quantize all `4` groups of `8`: `c[j] = nearest_int(mul(fma(id, ax8[j], -1.0), 0.5)).clamp(0, 2) as u8`;
       if `map[grid_key8(c)] < 0`, refine with `iq2_find_best_neighbour(..., d_cand)`.
     - Unfused ordered sums over `j in 0..32` (`q = (2 * l[j] + 1) as f32`):
       `suml2 = add(suml2, mul(mul(w[j], q), q))`, `sumlx = add(sumlx, mul(mul(w[j], ax[j]), q))`.
       Fail closed on `NaN`. Accept iff `suml2 > 0.0 && mul(sumlx, sumlx) > mul(best, suml2)`:
       `scale = div(sumlx, suml2)`, `best = mul(sumlx, scale)`, `best_l = l`.
   - Post-search refinement (whenever `scale > 0.0`, all `4` groups): re-quantize all `4` groups with
     `id = div(1.0, scale)` and `scale`, recompute unfused `suml2`/`sumlx` over `j in 0..32`, and if
     `suml2 > 0.0` set `scale = div(sumlx, suml2)`.
   - Negative scale flip: if `scale < 0.0`, invert `s7[l] = (!s7[l]) & 0x7f` and `scale = -scale`.
   - Pack `aux32[2*ib32] |= (idx as u32) << (8 * g)` and `aux32[2*ib32 + 1] |= u32::from(s7[g]) << (7 * g)`.
   - Super-block packing: if `max_scale == 0.0`, emit `[0u8; 66]`. Else `d = div(max_scale, 31.0)`,
     `d16 = scale16(d)` (no scale multiplier), `id = div(1.0, d)`,
     `aux32[2*ib32 + 1] |= (nearest_int(mul(fma(id, scales[ib32], -1.0), 0.5)).clamp(0, 15) as u32) << 28`;
     emit `d16` (`2` LE B) and `aux32[0..16]` (`64` LE B).
3. **`IQ2_XS` (`16` sub-blocks of `16` weights, `ib16 in 0..16`):**
   - Weights and 7-bit even-parity signs (`2` groups of `8`) identical to `IQ2_XXS`; zero cutoff
     `max < 1e-15f32` (`0x26901d7d`).
   - Scale search (`is in -9..=9`, `delta = 0.1f32`): initialize `scale = div(max, 5.0)`, `best = 0.0f32`,
     `best_l = [0u8; 16]`, `best_in_grid = [true, true]`. For each `is`:
     `id = div(fma(is as f32, 0.1, 5.0), max)`, `d_cand = div(1.0, id)`, quantize `2` groups of `8`,
     compute unfused ordered `suml2` over `j in 0..16` (fail closed on `NaN`); if `suml2 > 0.0`,
     compute unfused ordered `sumlx` (fail closed on `NaN`) and accept iff
     `mul(sumlx, sumlx) > mul(best, suml2)`.
   - Post-search refinement (iff `(!best_in_grid[0] || !best_in_grid[1]) && scale > 0.0`): re-quantize
     only groups with `!best_in_grid[g]` at `id = div(1.0, scale)` / `scale`, recompute `sumlx`/`suml2`,
     and update `scale = div(sumlx, suml2)` when `suml2 > 0.0`.
   - Negative scale flip (`s7[l] = (!s7[l]) & 0x7f`); pack `qs[2*ib16 + g] = (idx as u16) | (u16::from(s7[g]) << 9)`.
   - Super-block packing: if `max_scale == 0.0`, emit `[0u8; 74]`. Else `d = div(max_scale, 31.0)`,
     `d16 = scale16(d)` (no scale multiplier), `id = div(1.0, d)`, pack 4-bit `ls[ib16]` nibble pairs
     into `scales[8]`; emit `d16` (`2` LE B), `qs[32]` (`64` LE B), `scales[8]`.
4. **`IQ2_S` (`16` sub-blocks of `16` weights, `ib16 in 0..16`):**
   - Weights: with `qw`, `mul(qw_sub[j], sqrt(fma(xb[j], xb[j], sigma2)))`; without `qw` (`None`),
     `fma(0.25, sigma2, mul(xb[j], xb[j]))`. Fail closed on `NaN`; `sw[j] = sqrt(w[j])`.
   - Signs & magnitudes (`2` groups of `8`): full 8-bit signs, no parity flip.
   - Zero cutoff: `max < 1e-8f32` (`0x322bcc77`).
   - Scale search (`is in -9..=9`, `delta = 0.1f32`) and off-grid-only post-search refinement identical
     to `IQ2_XS`; negative scale flip uses full 8-bit `!signs[l]`.
   - Pack `qs[2*ib16 + g] = (idx & 0xff) as u8`, `signs[2*ib16 + g] = signs_g`,
     `qh[ib16 / 2] |= (((idx >> 8) & 3) as u8) << (2 * ((2 * ib16 + g) % 4))`.
   - Super-block packing: if `max_scale != 0.0`, `d = div(max_scale, 31.0)`,
     `d16 = scale16(mul(d, 0.9875f32))` (`0x3f7ccccd`), `id = div(1.0, d)` (un-multiplied `d`), pack
     4-bit `ls[ib16]` nibble pairs into `scales[8]`. Emit `d16` (`2` LE B), `qs[32]`, `signs[32]`,
     `qh[8]`, `scales[8]` (`82` bytes).

---

## 3. `llama-quantize` File Types, Fallbacks, and Tensor-Mixing Rules

| `QuantType` | CLI names | `general.file_type` | Default `GgmlType` | `--imatrix` | Non-256 fallback (`K % 32 == 0`) |
|---|---|---:|---|---|---|
| `IQ2XXS` / `IQ2XXSPure` | `iq2_xxs` / `iq2_xxs_pure` | `19` | `IQ2_XXS` | **Required** | `IQ4_NL` (`F16` if `K % 32 != 0`) |
| `IQ2XS` / `IQ2XSPure` | `iq2_xs` / `iq2_xs_pure` | `20` | `IQ2_XS` | **Required** | `IQ4_NL` (`F16` if `K % 32 != 0`) |
| `IQ2S` / `IQ2SPure` | `iq2_s` / `iq2_s_pure` | `28` | `IQ2_XS` *(matches `llama-quantize` 1.2.0 even under `--pure`)* | **Required** | `IQ4_NL` (`F16` if `K % 32 != 0`) |
| `IQ2M` / `IQ2MPure` | `iq2_m` / `iq2_m_pure` | `29` | `IQ2_S` | **Required** | `IQ4_NL` (`F16` if `K % 32 != 0`) |

### Tensor-Mixing Rules (Non-Pure `IQ2XXS`, `IQ2XS`, `IQ2S`, `IQ2M`, and `IQ3XXS`)

All four non-pure `IQ2_*` modes are K-mixes (`QuantType::is_k_mix() == true`), requiring
`{arch}.block_count > 0` and an architecture in `K_MIX_ARCHS`, and applying Inkling 2 `Q8_0`
promotion:

1. **`Output` or tied `TokenEmbd`:** `Q5_K` (`Q8_0` if `K % 256 != 0`) for all four `IQ2_*` mixes.
2. **Untied `TokenEmbd`:** `Q2_K` (`IQ2_XXS`, `IQ2_XS`) or `IQ3_S` (`IQ2_S`, `IQ2_M`).
3. **`n_expert == 8`:** `AttnK` / `AttnV` -> **`Q4_K`** (not `Q8_0`), `AttnOut` -> `Q5_K` for all
   four `IQ2_*` mixes.
4. **`n_expert != 8` (`is_70b` ignored on `IQ2_*`):**
   - `AttnV`: `Q4_K` if `n_gqa >= 4 || n_expert >= 4`, else `Q2_K` (`IQ2_XXS`/`IQ2_XS`) or `IQ3_S`
     (`IQ2_S`/`IQ2_M`).
   - `AttnOut`: keeps default (`IQ2_XXS`/`IQ2_XS`) or promotes to `IQ3_S` (`IQ2_S`/`IQ2_M`).
5. **`FfnDown` (all `n_expert`, including `n_expert == 8`):** raw counter `i_ffn_down < n_layer / 8`
   (not `get_layer_info` or `use_more_bits`): `Q2_K` (`IQ2_XXS`/`IQ2_XS`) or `IQ3_S`
   (`IQ2_S`/`IQ2_M`), else default.
6. **Non-pure `IQ3XXS` (`Category::AttnQ` added):** `AttnQ` and non-8-expert `AttnK` now map to
   `IQ2_S` (`n_expert == 8` keeps `AttnK`/`AttnV -> Q8_0`, `AttnOut -> Q5_K`, `AttnQ -> IQ2_S`),
   making non-pure `iq3_xxs` whole-file byte-identical to `llama-quantize IQ3_XXS`.

---

## 4. Pinned Failure Strings & Numerical Tolerances

- **Encoder validation (`name in {iq2_xxs, iq2_xs, iq2_s}`):**
  `"{name}: row of {n} values is not a multiple of 256"`,
  `"{name}: value {v} at index {i} is not finite"`,
  `"{name}: {w} weights for {n} values"`,
  `"{name}: weight {v} at index {i} is not finite"`,
  `"{name}: weight {v} at index {i} is negative"`.
- **Missing per-tensor weights (`iq2_xxs`, `iq2_xs`):**
  - Row encoder (`iq2.rs`): `"{name}: importance weights are required"`.
  - Pre-write gate in `gguf_quantize::quantize` (checked for every quantised `IQ2_XXS` / `IQ2_XS`
    tensor — including default tensors under `iq2_s` / `iq2_s_pure` and explicit overrides — before
    `ReplacingFile::create`, so no output or partial file is written):
    `"tensor {t.name:?}: {name}: importance weights are required"`.
- **Scale overflow (`scale16` / search):**
  `"{name}: block {b}: d {v:e} is not representable in f16 (input too large)"`,
  `"{name}: block {b}: the scale search overflowed (input too large)"`.
- **Missing `--imatrix` (`PlanOverrides::validate_imatrix`, upfront incl. `--ple-only`):**
  `"{LABEL} requires an importance matrix (--imatrix), matching the reference quantiser"`
  (`LABEL in {IQ2_XXS, IQ2_XS, IQ2_S, IQ2_M}`).
- **Override `K % 256 != 0` (`gguf_write.rs`):**
  `"GGUF tensor {name:?}: row length {k} is not a multiple of the {TY} block size 256"`.
- **Tolerances:** T0 encoder `0-ULP` deterministic across runs/`--threads`/3-D MoE slabs, 0 diff
  blocks vs `libggml-base.1.3.0.dylib` (pinned FNV-1a), whole-file byte-identical vs
  `llama-quantize` 1.2.0; T2 Exact `0-ULP` `GPU == CPU == dequant_f32`; T1 Fast `0-ULP` repeat
  (`abs <= 1e-2, rel <= 5e-3` F32/F16, `1.5e-2` at `K = 512`; `abs <= 3e-2, rel <= 2.5e-2` BF16).
