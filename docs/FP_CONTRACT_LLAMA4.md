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

The canvas uses the smallest fitting scale, or the greatest scale below one when every
canvas requires shrinking. Equal scales prefer the smallest area. Bilinear RGB8 resize
and zero padding on the right and bottom produce square tiles in raster order. Each tile uses
planar F32 normalization and channel/row/column patch features. Append CLS after the patch
rows and add the learned position table before the optional pre-LayerNorm.

Each head uses adjacent RoPE pairs. The first `head_dim / 4` pairs use patch X + 1,
and the second `head_dim / 4` pairs use Y + 1.
Both axes share the inverse frequencies for a rotary dimension of `head_dim / 2`. CLS uses
zero on both axes. Pre-LayerNorm blocks use unbiased bidirectional attention and erf GELU
in the FFN. After optional post-LayerNorm, drop CLS and gather each spatial group as
`(output_y, output_x, inner_y, inner_x, channel)`. The bias-free projector applies
`mlp.1 → erf GELU → mlp.2 → erf GELU → fc` and emits F32.

Tiles are evaluated individually. A single tile follows the image separator. Multiple tiles
use X separators between columns and a Y separator after every row, followed by the image
separator and a bilinear square thumbnail of the original image. Separator rows are cached
once from the host token embedding. Spliced image rows advance the language model's regular
1D positions. Fast attention falls back to T2 at head dimension 88. Exact CPU/Metal and whole-image chunked/one-shot prefill agree at 0 ULP.
The independent F64 vision oracle uses `max_abs_diff <= 1e-4 * max(max_abs_ref, 1.0)`.
