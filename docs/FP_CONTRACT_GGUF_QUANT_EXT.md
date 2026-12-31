# Floating-Point Contract: Extended GGUF Quantisation Encoders (`Q4_0`, `Q5_1`, `Q3_K`)

Companion to [FP_CONTRACT.md](FP_CONTRACT.md) ("GGUF quantisation (encoder)") and
[QUANTIZE.md](QUANTIZE.md). Defines the deterministic per-row `reference::gguf_quant` encoders for
`Q4_0`, `Q5_1`, and `Q3_K` (both the plain `_ref` path without importance weights and the
`--imatrix` weighted `_impl` path), matching Homebrew `llama.cpp` 1.2.0 / `ggml` 1.3.0 (`7b923e60a`; derived from the 1.1.1 / `ggml` 1.2.0 source at `1579b02`,
AppleClang arm64) byte-for-byte.

All arithmetic runs through `reference::ops::ieee` (`add`, `sub`, `mul`, `div`, `fma`, `sqrt`: plain IEEE-754 binary32, subnormals kept, as llama.cpp on the CPU) and
`reference::fp` (`f32_to_f16`, `f16_to_f32`). These row encoders reject non-finite
inputs, non-finite or strictly negative importance weights, and `f16` scale overflow.
`-0.0` importance weights are accepted.

---

## 1. `Q4_0` (`18` bytes per `32` values: `f16 d`, `qs[16]`)

### 1.1 Plain (`weights == None`, `quantize_row_q4_0_ref`)

For each 32-element block `blk`:
1. `amax` and signed `mx` (first on ties): starting from `(amax, mx) = (0.0, 0.0)`, for `v` in
   `blk`: if `amax < |v|` then `(amax, mx) = (|v|, v)`.
2. `d = mul(mx, -0.125)` (`-1/8` is exact in IEEE `f32`), `id = if d != 0.0 { div(1.0, d) } else { 0.0 }`.
3. Stored scale `d16 = scale16(d)` (`f32_to_f16`, error on Inf/NaN).
4. Quants (against unrounded `f32` `id`, unfused `fmul` + `fadd`):
   for `j in 0..32`, `q[j] = ((add(mul(blk[j], id), 8.5) as i32 as i8).min(15)) as u8`.
   (A zero block stores `d = +0.0` or `-0.0` from `mul(0.0, -0.125) = -0.0` when `mx == +0.0`, and
   `q[j] = 8` everywhere.)
5. Pack `d16` (2 LE bytes), then `16` nibble bytes `(q[j] & 0xf) | ((q[j + 16] & 0xf) << 4)` for
   `j in 0..16`.

### 1.2 Importance-Weighted (`weights == Some(qw)`, `quantize_row_q4_0_impl`, per tensor row)

1. Whole-row mean square (fused scalar `fmadd` loop):
   `sum_x2` accumulated left-to-right over `v` in `row` via `fma(v, v, s)` from `+0.0f32`;
   `sigma2 = div(sum_x2, row.len() as f32)`.
2. For each 32-element block `b`:
   - `w[j] = mul(qw[32 * b + j], sqrt(fma(blk[j], blk[j], sigma2)))` for `j in 0..32`.
   - `d = make_qx(blk, 8, Some(&w), &mut q)` (`n = 32, nmax = 8`, `rmse_type = 1`, error if `d.is_nan()`).
   - Stored scale `d16 = scale16(d)`; quants `q[0..32]` (`l + 8` in `0..=15`, not recomputed against
     `f16(d)`) packed into `qs[16]` as above.

---

## 2. `Q5_1` (`24` bytes per `32` values: `f16 d`, `f16 m`, `u32 qh`, `qs[16]`)

### 2.1 Plain (`weights == None`, `quantize_row_q5_1_ref`)

For each 32-element block `blk`:
1. `min` initialised to `f32::MAX` (`0x7f7fffff`), `max` initialised to `-f32::MAX` (`0xff7fffff`);
   for `v` in `blk`: if `v < min` then `min = v`; if `v > max` then `max = v`.
2. `d = div(sub(max, min), 31.0)`, `id = if d != 0.0 { div(1.0, d) } else { 0.0 }`.
3. Stored header `d16 = scale16(d)`, `m16 = scale16(min)`.
4. Quants (against unrounded `f32` `min` and `id`, unfused `fsub`, `fmul`, `fadd`, truncated via
   `fcvtzs` and masked to low byte):
   for `j in 0..32`, `q[j] = (add(mul(sub(blk[j], min), id), 0.5) as i32) as u8`.
5. Pack `d16`, `m16`, `u32 qh` (bit `j` = `(q[j] >> 4) & 1` for `j < 16`, bit `j + 16` =
   `(q[j + 16] >> 4) & 1`), and `16` low-nibble bytes `(q[j] & 0xf) | ((q[j + 16] & 0xf) << 4)`.

### 2.2 Importance-Weighted (`weights == Some(qw)`, `quantize_row_q5_1_impl`, per tensor row)

1. Whole-row `sigma2 = div(sum_x2, row.len() as f32)` with `sum_x2` accumulated via `fma(v, v, s)`.
2. For each 32-element block `b`:
   - `w[j] = mul(qw[32 * b + j], sqrt(fma(blk[j], blk[j], sigma2)))` for `j in 0..32`.
   - `(d, the_min) = make_qkx3(blk, &w, 31, &mut q)` (`n = 32, nmax = 31, rmin = -0.9, rdelta = 0.05, nstep = 36`; error if `d.is_nan() || the_min.is_nan()`).
   - Stored header `d16 = scale16(d)`, `m16 = scale16(-the_min)` (sign bit of `the_min` inverted via
     IEEE negation `-the_min`, matching `mvn` + bit-31 sign assembly in `libggml-base`).
   - Pack `d16`, `m16`, `qh`, and `qs[16]` directly from `make_qkx3`'s `q` (quants are not
     recomputed against `f16(d)` / `f16(m)`).

---

## 3. `Q3_K` (`110` bytes per `256` values: `hmask[32]`, `qs[64]`, `scales[12]`, `f16 d`)

### 3.1 Plain (`weights == None`, `quantize_row_q3_K_ref` / `make_q3_quants` with `do_rmse = true`)

For each 256-element super-block `x` (`16` sub-blocks `xs` of `16` values):
1. **Sub-block search (`make_q3_quants`):**
   - Find `(amax, max)` over `xs[0..16]`: if `|v| > amax` then `(amax, max) = (|v|, v)`.
   - If `amax < GROUP_MAX_EPS` (`1e-15f32`): `l_sub.fill(0)`, `scales[j] = 0.0`.
   - Otherwise:
     - `iscale = div(-4.0, max)` (`fdiv(4.0, max)` then `12582912.0 - (4.0/max) * x[i]`, which is
       identical bit-for-bit to `nearest_int(mul(div(-4.0, max), x[i]))` because IEEE `div(-4.0, max) == -div(4.0, max)` and `mul(-a, b) == -mul(a, b)`).
     - Initial signed quants `ls[i] = nearest_int(mul(iscale, xs[i])).clamp(-4, 3)` for `i in 0..16`.
     - Accumulate `sumlx` and `suml2` from `+0.0f32` in index order `i = 0..16` with unfused `fadd`:
       `w_i = mul(xs[i], xs[i])`; `sumlx = add(sumlx, mul(mul(w_i, xs[i]), ls[i] as f32))`;
       `suml2 = add(suml2, mul(mul(w_i, ls[i] as f32), ls[i] as f32))`.
     - Up to `5` coordinate-refinement sweeps (`it in 0..5`):
       `n_changed = 0`; for `i in 0..16`:
       - `w_i = mul(xs[i], xs[i])`; `lf = ls[i] as f32`;
       - `slx = fma(-mul(xs[i], w_i), lf, sumlx)`; if `slx <= 0.0 || slx.is_nan()` continue;
       - `sl2 = fma(-mul(lf, w_i), lf, suml2)`;
       - `new_l = nearest_int(div(mul(xs[i], sl2), slx)).clamp(-4, 3)`;
       - if `new_l != ls[i]`:
         `nf = new_l as f32`;
         `slx2 = fma(mul(xs[i], w_i), nf, slx)`;
         `sl22 = fma(mul(w_i, nf), nf, sl2)`;
         if `sl22 > 0.0 && mul(suml2, mul(slx2, slx2)) > mul(mul(sumlx, sumlx), sl22)`:
         `ls[i] = new_l; sumlx = slx2; suml2 = sl22; n_changed += 1`.
       - if `n_changed == 0` break.
     - Store `l_sub[i] = (ls[i] + 4) as u8` (`0..=7`);
       `scales[j] = if suml2 > 0.0 { div(sumlx, suml2) } else { 0.0 }` (error if `scales[j].is_nan()`).
   - Track `(max_abs, max_scale)`: if `|scales[j]| > max_abs` then `(max_abs, max_scale) = (|scales[j]|, scales[j])`.
2. **6-bit signed sub-block scale coding (`scales[12]` + `f16 d`):**
   - `sc_bytes = [0u8; 12]`.
   - If `max_scale != 0.0`:
     - `iscale = div(-32.0, max_scale)`; `d16 = scale16(div(1.0, iscale))`.
     - For `j in 0..16`:
       `l = nearest_int(mul(iscale, scales[j])).clamp(-32, 31) + 32` (`u8` in `0..=63`);
       pack low 4 bits into `sc_bytes[j]` (`j < 8`) or high 4 bits of `sc_bytes[j - 8]` (`j >= 8`),
       and top 2 bits `l >> 4` into `sc_bytes[8 + (j % 4)]` shifted by `2 * (j / 4)`.
   - Else `d16 = 0u16`.
3. **Final quants & super-block packing:**
   - Recompute `big_l` against stored `f16(d16)` and unpacked 6-bit signed scale `s - 32`:
     for `j in 0..16`, `dl = mul(f16_to_f32(d16), (unpacked_s6(j) as i32 - 32) as f32)`;
     if `dl != 0.0`, for `i in 0..16`:
     `big_l[16 * j + i] = (nearest_int(div(x[16 * j + i], dl)).clamp(-4, 3) + 4) as u8` (if `dl == 0.0`,
     `big_l` keeps the sub-block search's `l_sub`).
   - Split `big_l[0..256]` into `hmask[32]` (bit `e / 32` of `hmask[e % 32]` set iff `big_l[e] >= 4`,
     subtracting `4` when set) and `qs[64]` (`2` halves of `128` elements: `qs[32 * h + l]` packs
     2-bit crumbs at `128 * h + 32 * t + l` for `t in 0..4`).
   - Emit `hmask[32]`, `qs[64]`, `sc_bytes[12]`, `d16` (`110` bytes).

### 3.2 Importance-Weighted (`weights == Some(qw)`, `quantize_row_q3_K_impl`)

For each 256-element super-block `(x, qw)`:
1. `sum_x2` over `256` elements with unfused `add(s, mul(v, v))`; `sigma2 = mul(add(sum_x2, sum_x2), 1.0 / 256.0)` (`2 * sum_x2 / 256`, exact).
2. For each sub-block `j in 0..16` (`xs = &x[16*j..16*j+16]`):
   - `w[l] = mul(qw[16 * j + l], sqrt(fma(xs[l], xs[l], sigma2)))` for `l in 0..16`.
   - `sw[j]` = ordered sum of `w[0..16]` via `add(s, v)`.
   - `scales[j] = make_qx(xs, 4, Some(&w), &mut big_l[16 * j..16 * j + 16])` (`n = 16, nmax = 4`).
3. Super-block scale and 16 sub-block 6-bit codes via `make_qx(&scales, 32, Some(&sw), &mut ls_16)`
   (`n = 16, nmax = 32`, producing `ls_16[j] in 0..=63` and `d_block`); `d16 = scale16(d_block)`.
4. Pack `ls_16[0..16]` into `sc_bytes[12]` identically to §3.1, run §3.1 step 3 final-quant
   recomputation against `f16(d16)` and unpacked `(s - 32)`, and pack `(hmask, qs, sc_bytes, d16)`.


## 4. `QuantType` Mixing Rules & 3-D Per-Expert Importance Matrices

Pinned against `llama.cpp` `src/llama-quant.cpp` (source read at `1579b02`, 1.1.1; outputs verified against `llama-quantize` and `libllama`, now 1.2.0 / `7b923e60a`):

1. **Row-length fallbacks (`fallback`), explicit alignment checks (`explicit_type`), and `--imatrix` gating (`validate_imatrix`):** When `dims[0]` is not a multiple of the target block size, and `dims[0] % 32 == 0`: `Q6_K -> Q8_0`, `Q5_K -> Q5_1`, `Q4_K -> Q5_0`, `Q3_K -> Q4_0`, `Q2_K -> Q4_0`, and `IQ4_XS / IQ3_XXS / IQ3_S / IQ2_XXS / IQ2_XS / IQ2_S / IQ1_S / IQ1_M -> IQ4_NL`. Any other target whose row does not fit its own block (including those thirteen when `dims[0] % 32 != 0`, and `Q8_0` / `IQ4_NL` / `NVFP4` / `TQ1_0` / `TQ2_0`) falls back to `F16` under the default plan. Explicit overrides (`--tensor-type` including when repeating the base type, `--output-tensor-type` untied or tied, `--token-embedding-type`, and `plan_ple_only`) targeting `NVFP4` (`K > 0 && K % 64 == 0`) or `TQ1_0`/`TQ2_0` (`K > 0 && K % 256 == 0`) bypass `fallback` via `explicit_type` and fail closed with `Error::InvalidArgument` before writing. `PlanOverrides::validate_imatrix` enforces upfront `--imatrix` for `IQ3_XXS`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ2_M`, `IQ1_S`, `IQ1_M` (and `*_pure`; [FP_CONTRACT_GGUF_QUANT_IQ3.md](FP_CONTRACT_GGUF_QUANT_IQ3.md), [FP_CONTRACT_GGUF_QUANT_IQ2.md](FP_CONTRACT_GGUF_QUANT_IQ2.md), [FP_CONTRACT_GGUF_QUANT_IQ1.md](FP_CONTRACT_GGUF_QUANT_IQ1.md)), and refuses `--imatrix` with `--type nvfp4|tq1_0|tq2_0` unless at least one override (`tensor_types`, `output_tensor_type`, `token_embedding_type`) selects a weighted format (`uses_imatrix`).
2. **Quantisation exclusions (`allows_quantization`):** A tensor keeps its source type (`out[i] = t.ty`) unless `n_dims >= 2`, the name ends with `weight`, and none of the following hold: `leave_output_tensor` and the name is exactly `output.weight`; `contains` `_norm.weight`, `ffn_gate_inp.weight`, `ffn_gate_inp_shexp.weight`, `ffn_gate_tid2eid.weight`, `ssm_conv1d.weight`, `rope_freqs.weight`, `mm.a.code_embd`, `engram_gate.weight`, `engram_kv_b.weight`, `engram_hc_scale.weight`, `indexer_compressor_ape.weight`, `indexer.q_proj.weight`, `indexer.k_proj.weight`, `indexer.attn_q_b.weight`, `indexer.attn_k.weight`, or `indexer.proj.weight`; `is_unquantized_hc_param` (`contains("hc_")` and the name ends with `_fn.weight`, `_base.weight`, `_scale.weight`, or `_mix.weight`); or `is_unquantized_inkling2_param` (`ends_with("res_query.weight")`, `contains` `loop_msg_query.weight`, `attn_q_clip.weight`, `attn_rel_clip.weight`, `attn_rel_bias.weight`, `attn_k_conv.weight`, `attn_v_conv.weight`, `attn_post_conv.weight`, `ffn_post_conv.weight`, or `loop_{q,k,v,ffn}_ctrl_{down,gain,forget}.weight`). Other `engram_*` / `indexer*` names are not excluded by these predicates.
3. **K-quant mixing (`K_MIX_ARCHS`, 21 names, one shared rule set):** `llama`, `llama4`, `qwen2`, `qwen3`, `qwen2moe`, `qwen3moe`, `qwen35`, `qwen35moe`, `gemma4`, `phi3`, `deepseek2`, `kimi_k2`, `mistral4`, `glm4_moe_lite`, `glm_moe_dsa`, `gpt-oss`, `mistral3`, `qwen4exp`, `nemochonk`, `inkling2`, `inkling2_loop`.
   - `output.weight`, or a tied `Category::TokenEmbd` tensor when no `output.weight` is present (`token_embd.weight` and `per_layer_token_embd.weight`): `Q5_K` (`Q8_0` if `dims[0] % 256 != 0`) for `IQ3_XXS`, `IQ2_XXS`/`IQ2_XS`/`IQ2_S`/`IQ2_M`, and `IQ1_S`/`IQ1_M`; `Q6_K` (`Q8_0` if `dims[0] % 256 != 0`) for every other non-pure target except `Q8_0`. `MXFP4MoE` forces that output / tied embedding to `Q8_0` instead.
   - **Inkling 2 sink & dynamic-conv projections (`is_inkling2_q8_promoted`):** in non-pure K-mixes (`qt.is_k_mix()`, unless overridden by `--tensor-type`), `attn_sink_proj.weight`, `attn_k_conv_proj.weight`, and `attn_v_conv_proj.weight` promote to `Q8_0`.
   - When `expert_count == 8`: `AttnK` (`attn_k.weight`) and `AttnV` (`attn_v`, `attn_qkv`, `attn_qkv_gate`, `attn_kv_b`) promote to `Q4_K` for `IQ1_S`/`IQ1_M`/`IQ2_XXS`/`IQ2_XS`/`IQ2_S`/`IQ2_M` and `Q8_0` for every other non-pure target except `Q8_0` (`i_attn_v` still increments on `AttnV`). `MXFP4MoE` is assigned on the earlier arm (`MXFP4` when `dims[2] > 1`, otherwise `Q8_0`) and does not use this promotion. `AttnOut` (`attn_output.weight` and `attn_output_a.weight`) promotes to `Q5_K` only for `Q2_K`, `Q3_K_S`, `Q3_K_M`, `Q4_K_S`, `Q4_K_M`, `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ2_M`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, and `IQ4_XS` (`QuantType::Q2K | Q3KS | Q3KM | Q4KS | Q4KM | IQ1S | IQ1M | IQ2XXS | IQ2XS | IQ2S | IQ2M | IQ3XXS | IQ3S | IQ4NL | IQ4XS`). Every other quant type on that `AttnOut` tensor, including `Q3_K_L`, `Q2_K_S`, and `Q5_K_*`, keeps `qt.base()` and does not take the `expert_count != 8` `AttnOut` rules.
   - Otherwise:
     - `AttnV` (`(i_attn_v, n_attn_v)` in `(layer, name)` visit order): `Q6_K` on `use_more_bits(i_attn_v, n_attn_v)` for `Q4_K_M` / `Q5_K_M` (else `Q5_K` on `is_70b` under `Q4_K_M`); `Q5_K` if `i_attn_v < 2 || is_70b` else `Q4_K` under `Q3_K_M`.
     - `AttnOut`: `Q4_K` under `Q3_K_M`.
     - `FfnDown` (`(idx, n)` where `idx = layer_of(name)` when `expert_count >= 2`, else running `i_ffn_down`). When `expert_count >= 2` the layer must be `< block_count + nextn_predict_layers` (`{arch}.nextn_predict_layers`, `0` when absent); `n` stays `block_count` (or the `ffn_down` count when `block_count` is 0), so an accepted MTP layer is still scored by `use_more_bits(idx, block_count)`. A layer outside `0..upper` is `Error::Format` (`MoE ffn_down tensor {name:?} has layer {l} outside 0..{upper}`, `plan.rs`). The mix is: `Q6_K` on `use_more_bits(idx, n)` for `Q4_K_M` / `Q5_K_M`; `Q5_K` if `idx < n / 16` else `Q4_K` under `Q3_K_M`.
   - **`Q4_0` / `Q5_0` imatrix `FfnDown` (not `is_k_mix`, any architecture):** when `has_imatrix && idx < total / 8`, `Q4_0` promotes to `Q4_1` and `Q5_0` promotes to `Q5_1`. Other `FfnDown` rows stay at the base type. `i_ffn_down` increments either way. `idx` / `total` are `ffn_idx` (`layer_of` when `expert_count >= 2`, else the running counter; `total` is `block_count` when it is non-zero).
4. **3-D MoE importance matrices & unified `64 MiB` streaming slabs:** For a 3-D expert tensor
   `dims = [ne0, ne1, ne2]` (`E = ne2` expert matrices of `ne1` rows of width `ne0`), an imatrix
   entry of `ne2 * ne0` values (`sum2` shape `[ne0, ne2]`) slices `&weights[m * ne0..(m + 1) * ne0]`
   for every row of expert `m in 0..ne2` (`row / ne1 == m`). For 2-D and 3-D tensors
   (`t.dims.len() >= 2`), `gguf_quantize::quantize` plans an ascending row slab size `slab_rows`
   under `SLAB_BUDGET_BYTES = 64 MiB` (`gguf_write::slab_rows_for_budget`), with
   `row_budget = in_row + f32_row + out_row` (`f32_row = out_row = 0` on passthrough `ty == t.ty`,
   else `f32_row = 4 * ne0` and `out_row = (ne0 / ty.block_size()) * ty.type_size()`, or
   `(ne0 / 64) * 36` for `NVFP4` companions) and minimum alignment `min_rows = src.min_slab_rows(i)`
   (`head_dim` for HF Llama 2-D Q/K permutation in `HfSource`, and `1` for `Gguf`, `DiskGguf`,
   `NemoChonkSource`, and the `QuantSource` default; `gguf_quantize/source.rs:41-45, 229-233`),
   refusing any tensor whose minimum streaming unit `min_rows * row_budget` exceeds `64 MiB` with
   `Error::Unsupported("quantize: row of {bytes} bytes exceeds 64 MiB slab budget for \"{name}\"")`.
   The `64 MiB` slab bound holds for sources and transforms that honor the requested `slab_rows`
   (single- and multi-shard `DiskGguf`, `Gguf`, `NemoChonkSource`, and streamed `HfSource` 2-D/3-D
   transforms including head-aligned Llama Q/K permutation, `SsmOut`, `ExpertStack2D`,
   `ExpertSlice3D`, and `KvB`). Whole-tensor fallbacks remain for the public `QuantSource` trait
   default `visit_tensor_slabs` (`source.rs:33-39`, which delegates to `tensor_bytes`) and for
   built-in rank-2 HF `TensorSource::SsmConv1d` (`hybrid_moe/linear_attn.rs:51-58`,
   `hf_to_gguf/stream.rs:587-592`, `hf_to_gguf/tensors.rs:451-456`); the ordinary `quantize`
   consumer accepts callbacks larger than `slab_rows` provided the slice is a row multiple fitting
   within the remaining tensor rows (`gguf_quantize.rs:708-724`), whereas `NVFP4` companions
   re-chunk oversized callbacks to `slab_rows` (`gguf_quantize/nvfp4.rs:144-150`).
   Before allocating output buffers or tensor slabs, `quantize` calls
   `reference::gguf_quant::warm_tables(fmt)` for changed (`ty != t.ty`) quantized target formats
   (`IQ1`/`IQ2`/`IQ3`; `gguf_quantize.rs:675-682`). Passthrough tensors (`ty == t.ty`) copy raw
   bytes directly (`gguf_quantize.rs:714-715`), float targets (`F16`/`BF16`/`F32`) take cast
   branches in `encode_rows` (`gguf_quantize.rs:450-473`), and `NVFP4` companions encode via
   `encode_nvfp4_scaled` (`gguf_quantize/nvfp4.rs:205-230`). For ordinary quantized targets,
   `encode_rows` writes each row directly into a pre-allocated slab buffer via
   `reference::gguf_quant::quantize_row_into` (`gguf_quantize.rs:499-538`), incurring zero
   per-call heap allocations on successful quantized-row encoding after `warm_tables` (invalid
   length, weight, input, or scale-overflow error paths build owned `String` diagnostics;
   `reference/src/gguf_quant.rs:155-185, 223-259`) while preserving whole-row `sigma2` for
   weighted `Q4_0`/`Q4_1`/`Q5_0`/`Q5_1` and expert index `m = (first_row + slab_row + r) / ne1`
   across arbitrary slab boundaries. Single- and multi-shard `DiskGguf`
   (`gguf::open_split_files_unmapped`, zero `mmap`, zero GPU init), `Gguf`, zero-`mmap`
   `DiskSafeTensors`-backed `HfSource`, and zero-`mmap` `NemoChonkSource` produce whole-file
   byte-identical output to whole-tensor encoding
   (`tests/quantize_suite/{hf_stream,slab_cap,slab_cap_parity}.rs`).
