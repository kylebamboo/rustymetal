# FP Contract: Llama 4 (`llama4` / Scout & Maverick) Subsystems

Companion to [FP_CONTRACT.md](FP_CONTRACT.md), [FP_CONTRACT_ROPE.md](FP_CONTRACT_ROPE.md), and
[FP_CONTRACT_MOE_LORA.md](FP_CONTRACT_MOE_LORA.md). Pins the attention, routing, and RoPE
frequency-factor extensions required by `Llama4ForConditionalGeneration` (`general.architecture =
"llama4"`, e.g. **Llama-4-Scout-17B-16E** and **Llama-4-Maverick-17B-128E**).

Every step is a fixed composition of existing T2 primitives (`Array` / `reference::ops`), so
`Device::Gpu` and `Device::Cpu` produce identical bits on every run, and reverse-mode autodiff
(`LoraTrainer`) differentiates through both dense/attention LoRA and packed 3-D expert QLoRA.

---

Adapter activation checkpointing replays ordinary cacheless layer groups through `llama4_layer`.
Replay uses Exact matmul and attention and keeps Llama 4's iRoPE and sigmoid pre-input routing.
`check_replay_supported` refuses offloaded MoE experts.
[Activation checkpointing contract](FP_CONTRACT_GRAD_CHECKPOINT.md#1-activation-checkpointing).

## 1. iRoPE Schedule (`3` Chunked RoPE Layers + `1` Full-Context NoPE Layer)

Let `S_step = no_rope_layer_step` (`4` when chunked local attention is active; `0` disables NoPE
and chunking when `sliding_window == 0`), and `C_swa = attn_chunk_size` (`8192` tokens). Layer
`i in 0..num_layers` uses RoPE iff `S_step == 0 || (i + 1) % S_step != 0`.

### 1.1 Per-frequency RoPE factors (`rope_freqs.weight`)
When a GGUF checkpoint provides `rope_freqs.weight` (`[rotary_dim / 2]` in `f32`, precomputed
Llama-3 wavelength factors), each base inverse frequency `theta^(-2j / rotary_dim)` (`f64`) is
divided by `f64(rope_freqs[j])` before computing `tables_from_inv_freq`.

### 1.2 Chunked RoPE layers (`use_rope == true`)
1. **Interleaved RoPE (`traditional = true`):** `Q` and `K` are stored in native interleaved pair
   order `(2j, 2j + 1)` (not un-permuted on load) and rotated with `rope(..., traditional = true)`.
2. **Post-RoPE parameterless Q/K RMSNorm (`use_qk_norm`):** Enabled when `num_experts != 128`
   (true on Scout 16E, false on Maverick 128E). After RoPE, each head vector of `Q` and `K`
   (length `head_dim`) is normalised with unit gamma `1_{head_dim}` and `rms_norm_eps`:
   `Q = rms_norm(Q, 1_{head_dim}, eps)`, `K = rms_norm(K, 1_{head_dim}, eps)`.
3. **Disjoint chunked local causal mask (`C_swa = 8192`):** Query at absolute position
   `p = offset + r` lies in chunk `c = p / C_swa` and attends only to keys in its own chunk
   `c * C_swa <= j <= p` (`0.0` in `dt`, else `-inf`). Each active chunk `c` is attended by
   `attend_disjoint_chunks` over the chunk's `<= C_swa` K/V rows with a local causal mask
   (`offset = p_start - c * C_swa`), so positions before and after `C_swa` share that chunked
   attend and a bounded `<= C_swa` key span. The call runs only when `chunk_sz > 0 && need > chunk_sz`
   (`fast_attn` is `exec_mode == ExecMode::Fast`). A chunk takes `Array::try_fast_flash_attention`
   when that flag is set, the device is GPU, `head_dim` is 64, 128, 256 or 512, and
   `use_t1_flash_prefill(tq)` (`tq >= 16`) or `use_t1_flash_decode(tq, ku_len, false)`
   (`tq` in `1..=4` and `tk > 0`); otherwise `AttnImpl::Exact.attend`.

### 1.3 Full-context NoPE layers (`use_rope == false`)
1. RoPE and post-RoPE Q/K RMSNorm are skipped.
2. **Attention temperature scaling:** For query at absolute position `p = offset + r`, with
   `floor_scale = 8192.0` and `attn_scale = 0.1`:
   `b = floor(((p as f32) + 1.0) / floor_scale) + 1.0` (`f32`),
   `temp(p) = R_dt(1.0 + attn_scale * log_f32(b))` (using the contract's owned `log_f32`; note
   `temp(p) == 1.0` for all `p < 8191`),
   `Q[.., r, :] = Q[.., r, :] * temp(p)`.
3. Standard full causal mask `0 <= j <= p`.

### 1.4 Paged KV (`serve --paged-kv`, `forward_batch_tokens_paged`)
1. **Admitted modes:** Dense unquantised global KV only (serve/CLI resolves `--kv-quant auto` to
   dense `None` via `validate_and_resolve_path_paged_kv_llama4` / `precheck_loaded_llama4` /
   `resolve_kv_at_load_for_paged`, while direct `PagedPoolGeometry::from_model` and
   `PagedKvPool::for_model` refuse every `Some(quant)` including `KvQuant::Auto`; explicit
   quantised/sealed/sparse KV is refused with
   `"--paged-kv: Llama 4 paged KV supports dense unquantised global KV only"`) under
   `ExecMode::Exact` (CPU & GPU) and `ExecMode::Fast` (GPU). `AttnImpl::Flash` is admitted iff
   `C_swa == 0` with `head_dim <= 512` (`C_swa > 0` refuses `AttnImpl::Flash` with
   `"Llama 4 chunked iRoPE does not support AttnImpl::Flash"`). `Scaling::Dynamic` RoPE
   (`"--paged-kv: dynamic RoPE is not supported for Muse-Glimmer or Llama 4"`), chunked (`C_swa > 0`)
   schedules with zero global NoPE layers (`"--paged-kv: Llama 4 requires at least one global NoPE layer"`),
   and image tokens (`"Llama 4 image tokens run in the single-sequence forward"`) are refused.
2. **Matched segmentation for 0-ULP parity:** Exact paged (`Exact` CPU/GPU, and `Flash` when
   `C_swa == 0`) matches contiguous `LlamaModel::forward` at **0-ULP (`to_bits()`)** under matched
   per-slot call segmentation (same token spans per call; contiguous `forward` may otherwise split
   on `cache.forward_chunk()`).
3. **Global/pooled layers (`PagedKvPool`):** Under the chunked schedule (`C_swa > 0`), the
   `N_glo = L / S_step` full-context NoPE layers live in `PagedKvPool`. When `C_swa == 0`,
   `S_step == 0` as well (`gguf/config.rs:405-418`), so all `L` layers enter `PagedKvPool` while
   retaining their interleaved RoPE and configured post-RoPE Q/K RMSNorm path
   (`llama4/paged_forward.rs:184-195`). Single-token slots (`m_s == 1`) select their paged kernel
   by execution/attention mode (`kvcache/pool/attend.rs:207-216`): `Prim::KvAttentionPaged` under
   `ExecMode::Exact && AttnImpl::Exact` (zero masked rows, 0-ULP identical to contiguous Exact),
   `Prim::FlashAttentionPaged` under `ExecMode::Exact && AttnImpl::Flash` (`C_swa == 0`), and
   `Prim::FastKvAttentionPaged` under `ExecMode::Fast` on GPU. Under
   `ExecMode::Exact && AttnImpl::Exact`, multi-token slots (`m_s > 1`) write to the staged pool planes
   and lazily gather `[1, Hkv, need, D]` in `store_dt` (`write_and_attend_layer_exact_gather`) before
   calling `AttnImpl::Exact.attend` with `AttnMask::Causal { offset, window: 0 }`, preserving exact
   masked-row `+Inf`/`NaN` FMA semantics against contiguous `AttnImpl::Exact`; whenever any slot in
   such an `Exact && Exact` batch has `m_s > 1` (including mixed decode+prefill batches such as spans
   `[1, 2]`), every layer's residual output is staged as a sequential block root
   (`commit_with_block_roots`, `llama4/paged_forward.rs:144-155, 248-261`) so 1-layer gather
   intermediates match the modeled workspace budget. Only `C_swa == 0` `Flash`, `ExecMode::Fast`, and
   `Exact` batches where every slot has `m_s == 1` stay on the single-eval paged kernel path.
4. **Chunked local iRoPE layers (`C_swa > 0`, `PagedSeq::irope`):** Each slot retains only its
   currently open partial chunk `[chunk_start .. len)` (`<= C_swa` rows, budgeted capacity
   `irope_effective_rows(C_swa, ctx)` = `irope_rows_at(min(ctx, C_swa), C_swa)` for positive capped
   contexts `ctx > 0` or full `C_swa` when uncapped `None` / `Some(0)`, `geom_llama4.rs:57-68`,
   dropping to `None` / `0 B` at `len == 0` and every exact chunk seam `len % C_swa == 0`, with fresh
   chunks allocated into independent storage via `Prim::Copy` or padded concat). New `K`/`V` are cast
   to `store_dt` first. Under `ExecMode::Fast` on GPU, eligible multi-slot non-seam-crossing/non-seam-closing
   decode (`2 <= B <= MAX_FLASH_DECODE_BATCH`, `head_dim ∈ {64, 128, 256, 512}`, every
   `m <= T1_DECODE_SPLITK_MAX_TQ`) uses `Array::try_fast_flash_decode_batch` (`ring = 0`) directly in
   `store_dt`; otherwise when Tier T1 Flash is eligible (`use_t1`), `Array::try_fast_flash_attention`
   consumes `K`/`V` directly in `store_dt` (avoiding widening casts for both `need <= C_swa` and
   `need > C_swa`). On the `Exact` / non-T1 (`!use_t1`) branch, `need <= C_swa` keeps mixed-store
   `(Q: act_dt, K/V: store_dt)` operands through `AttnImpl::Exact`, whereas `need > C_swa` widens each
   piece via `store::widened(&ks, act_dt)` before attending and joins disjoint chunk outputs in query
   order (matching §1.2 and `llama4.rs:362-389`).
5. **Per-slot NoPE temperature elision:** In ragged batches, each slot independently computes its
   `f32` temperature vector and casts once to `act_dt` iff `S_step > 0 && floor_scale > 0 && off + m >= floor_scale`.
   Slots with `off + m < floor_scale` skip the multiply completely (no `* 1.0`), preserving exact
   raw bits (including signed zeros) even when sibling slots in the same batch are past the floor.
6. **Chunk-seam radix reuse, rewind, & transactional rollback (`irope.rs`, `pool_alloc.rs`):**
   `truncate(target)` and `fork_prefix(target)` first reject `target > len` with `Error::InvalidArgument`
   before checking iRoPE predicates (`pool_alloc.rs:328-345, 411-425`). For `target <= len`,
   `truncate(target)` admits `target == 0`, `target == len`, exact chunk seams `target % C_swa == 0`
   (clearing the open chunk to `0 B`), or targets inside the currently open chunk
   (`len % C_swa != 0 && target / C_swa == len / C_swa`), and otherwise fails closed with
   `"prefix rewind target precedes retained Llama 4 iRoPE chunk"`. `fork_prefix(target)` admits `0`,
   `len`, and exact chunk seams `target % C_swa == 0` (`0 B` chunk copy); non-seam intermediate forks
   fail closed with
   `"paged_kv: cannot fork Llama 4 chunked iRoPE PagedSeq to non-chunk-boundary intermediate prefix"`.
   `reusable_radix_prefix(target)` returns `target` for exact anchors (`target == len`) and exact
   chunk seams (`0 < target < len && target % C_swa == 0`), and `0` for inadmissible earlier targets
   or `target > len` (`pool_alloc.rs:297-309`). Same-chunk same-shape GPU `Prim::WriteSlice` appends
   donate in place when exclusively owned, and `eval_with_donation` restores pre-step handles on
   `eval()` failure (`[0..off % C_swa)` untouched for `0-ULP` retry).

---

## 2. Sigmoid Pre-Input MoE Routing & Ungated Shared Expert

On sparse MoE layers (`(i + 1) % interleave_moe_layer_step == 0`):
1. **Raw-logit `top_k` selection:** Given token hidden state `h` (`[T, D]` in `dt`), router logits
   are widened to `f32`: `l = f32(router(h))` (`[T, E]`). The `k` active experts per token
   (`k = 1` on Scout and Maverick) are selected directly from `l` via `idx = top_k(l, k)`
   (`Prim::TopK`: bit-flushed comparison, `-0 == +0`, ties to lower expert index, ascending
   indices out).
2. **Sigmoid gating weight:** Selected logits `l_sel = gather_last(l, idx)` (`[T, k]`, `f32`) are
   mapped through the contract's `f32` sigmoid and rounded once to `dt`:
   `w = R_dt(sigmoid_f32(l_sel))` (`[T, k]`, no renormalization).
3. **Pre-input weighting (`weight_before_ffn`):** Unlike Qwen2/3-MoE (which scales expert outputs
   after `down_proj`), Llama 4 scales each routed slot's **input** before the expert projections
   (and before any packed-expert LoRA adapters on `switch_mlp.{gate,up}_proj`):
   `h_w = h.reshape([T, 1, D]).broadcast([T, k, D]) * w.reshape([T, k, 1])` (`[T, k, D]` in `dt`).
4. **Expert MLP & slot reduction:** `a = swiglu(gate_exps(h_w, idx), up_exps(h_w, idx))`,
   `y = down_exps(a, idx)` (`[T, k, D]`), folded sequentially across slots `s = 0..k`
   (`y[:, 0, :]` when `k == 1`).
5. **Ungated shared expert:** When `shared_expert.{gate,up,down}_proj` is present without
   `shared_expert_gate`, its output `shared_mlp(h)` is added directly: `out = y_routed + shared_mlp(h)`.

## 3. Vision projector (`clip.projector_type = "llama4"`)

Supported only on `llama4` causal hosts (`vision::attach` refuses other decoders and
`vision::load_store_for_encoder` refuses bidirectional encoders). Header inspection
(`mmproj::inspect_header`) and projector loading (`vision/llama4.rs`) validate metadata fail-closed:

- **Geometry & normalization bounds:** `clip.vision.image_size` (default `336`, `1..=2048`,
  divisible by `patch_size`), `clip.vision.projector.scale_factor` (default `2`, `1..=16`, dividing
  `grid = image_size / patch_size`), `clip.vision.image_max_tiles` (default `16`, `1..=16`),
  `head_dim = n_embd / n_head` positive and divisible by `4`, and finite `clip.vision.image_mean` /
  `image_std` with `std > 0`. (By contrast, `clip.vision.rope_theta` is not fail-closed:
  `vision.rs` silently falls back to `10_000.0` when absent, non-numeric, non-finite, or `<= 0.0`.)
- **Activation metadata:** `clip.use_silu = true` is refused; `clip.use_gelu = false` without
  `clip.use_gelu_erf = true` (QuickGELU) is refused; explicit `clip.use_gelu_erf = true` is
  accepted (even alongside `clip.use_gelu = false`). FFN and projector always evaluate owned erf GELU.
- **Token counts & limits:** Let `tpt = (grid / scale_factor)^2`. One tile emits `tpt + 1` tokens;
  `tiles > 1` emits `(tiles + 1) * (tpt + 1)` tokens. A single tile exceeding `MAX_MEDIA_TOKENS`
  (`tpt + 1 > 8192`) is refused at load as `Error::Format`. `--image-min-tokens` is refused
  (`Error::Unsupported`); `--image-max-tokens` below `tpt + 1` is refused (`Error::InvalidArgument`)
  and otherwise caps tiles to `clamp(max_tokens / (tpt + 1) - 1, 1, max_tiles)`. Manual invalid
  sizing rules (`align == 0`, `min_pixels == 0`, `max_pixels < min_pixels`, or zero `patch_size` /
  `n_merge`) fail closed (`Error::InvalidArgument` / `0` tokens). Canvas pixel count is capped at
  `MAX_PIXELS` (`2^25 = 33,554,432`).

The canvas uses the smallest fitting scale (`scale >= 1.0`), or the greatest scale below one when
every canvas requires shrinking; equal scales prefer the smallest tile count (`tx * ty`), then
narrower width. For a source image `(w, h)` inside the chosen canvas `(tw, th)` with tile side `s`,
the content is fit into `(min(tw, max(w, s)), min(th, max(h, s)))` without upscaling past
`max(orig, s)` to destination `(rw, rh)` using Pillow-compatible bilinear RGB8 resampling, then
zero-padded on the right and bottom to produce square tiles in raster order. Both bilinear resizes
— canvas fit `(dst_w, dst_h) = (rw, rh)` and multi-tile thumbnail `(dst_w, dst_h) = (s, s)` —
transpose the source before resizing and transpose the result back whenever `dst_w * h > MAX_PIXELS`
(`vision/preprocess.rs:resize_llama4`). Each tile uses planar
F32 normalization `(u8 / 255.0 - mean) / std` and channel/row/column patch features (`v.patch_embd`
as 4-D `[d, 3, p, p]` or flattened `[d, 3*p*p]`, bias-free). Append `v.class_embd` after the patch
rows and add `v.position_embd.weight` before the optional `v.pre_ln` LayerNorm.

Each head uses adjacent RoPE pairs (`traditional = true`). The first `head_dim / 4` pairs use patch
`X + 1`, and the second `head_dim / 4` pairs use `Y + 1`. Both axes share the inverse frequencies
for a rotary dimension of `head_dim / 2`. CLS uses zero on both axes. Pre-LayerNorm blocks
(optional biases on norms and linear projections) use unbiased bidirectional attention
(`scale = 1 / sqrt(head_dim)`) and erf GELU in the FFN. After optional `v.post_ln`, drop CLS and
gather each spatial group as `(output_y, output_x, inner_y, inner_x, channel)`. The bias-free
projector applies `mm.model.mlp.1 → erf GELU → mm.model.mlp.2 → erf GELU → mm.model.fc` and emits
F32.

Tiles are evaluated individually. A single tile follows the `<|image|>` separator. Multiple tiles
use `<|tile_x_separator|>` between columns and `<|tile_y_separator|>` after every row, followed by
`<|image|>` and a bilinear `s × s` thumbnail of the original image. Separator rows are embedded and
cached once in F32 from the host token embedding at `vision::attach` (standalone tile projection
without separators uses `VisionModel::encode_tiles`; `encode_sized` without attachment fails
closed). Prompt rendering disarms literal occurrences of `<|image_start|>`, `<|patch|>`,
`<|image_end|>`, `<|tile_x_separator|>`, `<|tile_y_separator|>`, and `<|image|>` with U+200B before
expanding the trusted per-process media marker (`vision::protect_llama4_markers`,
`serve::chat::template::encode_body`). Spliced image rows enter via `qwen4::mm::embed` and advance
the language model's regular 1D positions; batched multimodal forward (`b > 1`) is refused
(`llama4: batched (b > 1) multimodal forward is not supported`). Fast attention falls back to T2
(`t1_flash_attn_t2_fallback`) at head dimension 88. Exact CPU/Metal and whole-image chunked/one-shot
prefill agree at 0 ULP. The independent F64 vision oracle uses
`max_abs_diff <= 1e-4 * max(max_abs_ref, 1.0)`.
