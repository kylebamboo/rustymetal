# FP contract: LFM2 / LFM2-MoE

Tier T2 (`GPU == CPU`, 0-ULP) contract of the `lfm2moe` and `lfm2` GGUF architectures (Liquid AI LFM2-8B-A1B: 24
layers, 18 gated short convolutions and 6 grouped-query attention layers, two dense feed-forwards then 22 sparse MoE
ones with 32 experts, 4 used; the dense LFM2 models are the same graph with a SwiGLU MLP in every layer). Code:
`crates/rustymetal/src/lfm2.rs`, `gguf/lfm2.rs`, the shared block machinery in `nemotron_h.rs` and `nemotron_h/forward.rs`.
General rules: [FP_CONTRACT.md](FP_CONTRACT.md).

## 1. Architecture

Each layer is `x = x + op(RMSNorm(x))` then `x = x + ffn(RMSNorm(x))`, then the final RMSNorm (`token_embd_norm`) and
the LM head (tied to the embedding when there is no `output.weight`). No embedding scale, no soft cap. A layer's
operator is a short convolution iff `attention.head_count_kv[i] == 0`, else attention; a layer's feed-forward is dense
for `i < leading_dense_block_count` (all layers on `lfm2`), else MoE.

The decoder runs on the Nemotron-H block machinery ([FP_CONTRACT_NEMOTRON_H.md](FP_CONTRACT_NEMOTRON_H.md)): each layer is
two single-mixer blocks (operator, then feed-forward), so the cache, the serve prefix cache, `--kv-dtype`, chunked
prefill and every refusal below apply as they do there. `Config::num_layers` and the cache's slot count are the block
count (48 on LFM2-8B-A1B); only the attention blocks hold K/V, only the conv blocks a state.

- **Short convolution** (`ShortConv`), input `h = RMSNorm(x)`, all in f32 over contracted ops:
  1. `[b | c | x] = in_proj(h)` (three slices of `D`, in that order);
  2. `bx = b * x` (one rounded product);
  3. causal depthwise conv over `[previous K-1 rows | bx]`, `K` taps (3) in ascending order, products and sums rounded
     separately (the Gated DeltaNet's `conv_of_rows`), **no bias and no activation**;
  4. `y = c * conv` (rounded), `out_proj(y)`.

  The state is the last `K-1` rows of `bx`, `[B, K-1, D]` f32, in the cache's linear-state slot (the slot's scan state is
  one shared placeholder element), so checkpoints, rollback and the persisted-slot machinery apply unchanged. A one-call
  prefill, a chunked prefill and a token-by-token decode produce the same bits (tested).
- **Attention:** `H` query and `H_kv` key/value heads of `head_dim` (32 / 8 heads of 64), no biases. `q` and `k` get a
  per-head RMSNorm (weight `[head_dim]`, the RMS epsilon) then NEOX RoPE (`theta = rope.freq_base`, 1e6) over the whole
  head; `v` is unnormed; scale `1/sqrt(head_dim)`; causal; no sliding window, no gate. The K/V cache is the generic one
  (default store dtype bf16 under f32 activations, `--kv-dtype f32` for f32).
- **Dense feed-forward:** `down(silu(gate(x)) * up(x))`, the generic MLP (fused SwiGLU kernel).
- **MoE feed-forward** (`SparseMoe`, `moe::route_v3`): `s = sigmoid(router(x))` (f32); the top-k of `s + exp_probs_b`
  selects (ascending ids); the weights are `s` at the selected ids divided by `(sum + 1e-20)` (always on: the converter
  writes no `expert_weights_norm`), times `expert_weights_scale` (absent or 0: 1.0); each expert is
  `down(silu(gate(x)) * up(x))`; no shared expert. `expert_gating_func` must be sigmoid (2). `exp_probs_b` stays f32.
- **Activations** are f32 whatever the file's dtype (a float embedding is widened), as on Nemotron-H.

Refused at load: sliding-window attention (`attention.sliding_window`), the decision-head variants
(`decision_block_count`), any other gating function, attention layers of different head counts, partial RoPE
(`rope.dimension_count` below the head size), an unknown tensor name. Not supported on the loaded model (an
`Unsupported` error naming "LFM2"): LoRA / IA3 adapters and fine-tuning, residual steering and tapping, `excise`,
speculative decoding (`--draft-model`, n-gram lookup) and context shift (the conv state keeps no per-step snapshots).
`lfm2` (dense) is tested on a synthetic file only; no real dense LFM2 file has been run.

## 2. Tokenizer and chat template

`tokenizer.ggml.model = gpt2`, `pre = lfm2`: the Llama 3 pre-tokenizer with whole-token merge matching, a BOS prefix
(`add_bos_token`). The ids equal llama.cpp's on 40 corpus strings (`tests/lfm2/template.rs`, ignored, `RUSTYMETAL_LFM2_VOCAB`).

The real template (Liquid AI's LFM Open License, not committed) is ChatML with a BOS prefix, the system turn extended
by `<|tool_list_start|>[tool, ...]<|tool_list_end|>` when tools are given, tool results wrapped in
`<|tool_response_start|>` / `<|tool_response_end|>`, and non-string content written as JSON. It renders no assistant
tool calls. The committed stand-in (`tests/fixtures/lfm2_chat_template.jinja`, our own wording, 12 cases) renders byte for
byte as Python jinja2 (`scripts/gen_template_fixtures.py synthetic`), and the real one is checked locally against jinja2
(`... local --lfm2`, `tests/real_template_local.rs`, goldens git-ignored; 12 of 12 identical).

The model writes its calls as `<|tool_call_start|>[fn(arg=value, ...)]<|tool_call_end|>` (Pythonic). There is no
`ToolFamily` for that format: `serve` treats an LFM2 request with `tools` like a Qwen-JSON one, which the model does not
answer in, so tool calls come back as content (docs/SERVE_TOOLS.md).

## 3. Tests

`tests/lfm2/synth.rs`: a tiny `lfm2moe` file (layers `CCACA`, Q8_0 experts, tied head) and a dense `lfm2` one written in
the converter's tensor layout, against an independent f64 scalar oracle of the graph above (max logit difference below
5e-4): GPU == CPU bit for bit, one call == chunked prefill == token by token == the cache-less forward; the refusals;
`serve` answering a chat twice identically (the second reuses the stored state); resident weight bytes. Removing the RoPE
rotation or crossing `b` with `c` fails the oracle comparison by 4 and 17 in the logits. `tests/lfm2/real.rs` (ignored,
`RUSTYMETAL_LFM2_FILE`): chunked == token by token and the prefill peak against `kv_estimate` on the real file.

## 4. Measured

LFM2-8B-A1B Q4_K_M against the reference (perplexity 12 x 512, KLD, speed): [EVAL.md](EVAL.md), "LFM2-8B-A1B". Recurrent
state: 16 KB per conv layer and sequence (`K - 1 = 2` rows of `D = 2048` f32; 18 layers: 288 KB, constant in the context)
plus 12 KB of K/V per token (6 attention layers x 2 x 8 heads x 64 x bf16).

## 5. Fast-tier decode fusions (`ExecMode::Fast`)

Under `ExecMode::Exact` (`--exact`, `--t2`, `--cpu`, library defaults, and autodiff), **zero** `Prim::Fast*` primitives are
constructed; the Tier T2 `0-ULP` (`GPU == CPU`) contract above and `tests/lfm2/synth.rs` hold untouched. Under
`ExecMode::Fast` on `Device::Gpu` (when `!force_no_fast_fusion`), three decode fusions collapse single-token dispatch and
barrier overhead across LFM2, LFM2-MoE, and the shared Nemotron-H block loop while preserving Tier T0 (`0-ULP` repeat-run
`to_bits()` determinism on the same chip and OS, fixed reduction trees, ascending loops, no atomics):

1. **`Prim::FastLfm2ShortConv` (`t1_lfm2_shortconv_decode`, `msl/fast/shortconv_t1.metal`, `Domain::FastAttn`):**
   - **Trigger:** `ExecMode::Fast && Device::Gpu && !force_no_fast_fusion && T == 1 && F32 && K >= 2` (distinct from
     Inkling 2's `Prim::FastShortConv`).
   - **Schedule:** Reads `(proj [B, 1, 3*D], past [B, K-1, D], conv_w [D, K])` (`F32`) and writes one packed `[B * K, D]`
     `F32` buffer: rows `0..B` hold `y [B, 1, D]`, rows `B..B*K` hold `next [B, K-1, D]`, taken as zero-copy row-major
     slices. The `K - 2` shifted history rows of `next` are raw 32-bit `uint` copies of `past[:, 1..K-1, :]`, the newest
     state row is `bx = R(b * x)` (with bit-level canonical quiet NaN `0x7fc00000`), and the conv output accumulates
     `acc = sum_{j=0}^{K-1} tap_j * conv_w[d, j]` in ascending tap order `j = 0..K-1` followed by `y = R(c * acc)`.
   - **Tolerance class:** Persistent state `next` (`copy` rows and `bx = b * x`) is **`0-ULP` bit-identical (`to_bits()`)**
     to the unfused graph (`part(0) * part(2)`). Because `msl/fast/` compiles under `math_mode(fast)` and `fp contract(on)`
     (allowing FMA contraction of `tap_j * w_j + acc`), `y` does **not** claim `0-ULP` vs `conv_of_rows`: on non-cancelling
     inputs `y` stays within **`<= 4 ULP`** (`f32`; under near-exact tap cancellation, `|y - y_ref| <= 4 * 2^-23 * |c| * sum_j |tap_j * w_j|`), with `0-ULP` repeat-run GPU `to_bits()` determinism.
2. **`Prim::FastMoeRouteV3TopK` + `Prim::FastMoeCombineSigmoid` (`t1_moe_route_v3_topk_<lt>` + `t1_moe_combine_sigmoid_<lt>_<dt>`, `msl/fast/moe_route_t1.metal`, `Domain::FastMoe`):**
   - **Trigger:** `ExecMode::Fast && Device::Gpu && !force_no_fast_fusion && n_group == 1 && sigmoid_routing && 1 <= top_k <= 16 && top_k <= E <= 512` (with `F32` `exp_probs_b` when present).
   - **Schedule:** `t1_moe_route_v3_topk` (one 32-lane simdgroup per token row, 0 SRAM, 0 barriers) evaluates
     `s[e] = 1.0f / (1.0f + precise::exp(-f32(logits[e])))` (never `fast::exp`), `sel[e] = s[e] + bias[e]` in `f32`,
     selects the `top_k` entries first under `(desc_key(sel[e]), e)` (flushed subnormals, `-0 == +0`, ascending expert-ID
     tie-break, NaN last), and emits `idx: U32 [T, top_k]` sorted in **ascending expert-ID order**.
     `t1_moe_combine_sigmoid` recomputes `s_j = 1.0f / (1.0f + precise::exp(-f32(logits[idx[j]])))` in registers (0
     intermediate `w` buffer; `idx[j] >= E` yields canonical quiet NaN `0x7fc00000`), reduces `sum` with the 32-lane XOR
     butterfly of `sum_axes(-1)` (`offsets 16, 8, 4, 2, 1`), divides by `sum + 1e-20f` when `norm_topk_prob`, multiplies by
     `routed_scaling_factor` only when `!= 1.0f` (skipped at `1.0f`), rounds `w_j` once to the activation dtype, and
     accumulates `acc = fma(w_j, f32(y[j, d]), acc)` from `+0.0f` in ascending slot order `j = 0..top_k - 1` (matching
     `reference::linalg::dot_chain`).
   - **Tolerance class:** Because `Domain::FastMoe` does not link `math.metal`, `precise::exp` does not claim `0-ULP`
     against owned `exp_f32`. When expert selection margins exceed `precise::exp` last-bit rounding (`> 1e-5`), `idx` is
     exact (`to_bits()`) against `route_v3` and the combined `f32` output is within **`<= 8 ULP`** on non-cancelling rows
     (`|out - out_ref| <= 8 * 2^-23 * sum_j |w_j * y[j, d]|` under slot cancellation; `<= 2 ULP` in `bf16`/`f16`), with
     `0-ULP` repeat-run GPU `to_bits()` determinism.
3. **`Prim::FastAddRmsNorm` (`t1_attn_add_rms_norm_<dt>_<wt>`, `msl/fast/norm_t1.metal`, `Domain::FastAttn`):**
   - **Trigger:** `ExecMode::Fast && Device::Gpu && !force_no_fast_fusion && rows <= 16 && fast_fusion_caps().1 && out.dtype() == x.dtype()` (norm weight in `x.dtype()` or `F32`). Wired across the `N - 1` inter-block boundaries of
     `nemotron_h/forward.rs` (47 boundaries on 48-block LFM2-8B-A1B; the trailing `token_embd_norm` outside the loop is
     unfused).
   - **Schedule & tolerance class:** One 1024-thread threadgroup per row writes `[2, rows, n]`: plane `[0]` is
     `s = R(x + out)`, **`0-ULP` bit-identical (`to_bits()`)** to unfused `x + out`; plane `[1]` is
     `h = R(rms_norm(s, w, eps))` reduced over the 1024-thread `t1_norm_tg_sum` tree, bounded within **`<= 8 ULP`** in
     `f32` (`<= 3 ULP` in `bf16`/`f16`) against the unfused 256-thread `RmsNorm` and within a multi-step teacher-forced KL
     band (`mean KL < 1e-3`), with `0-ULP` repeat-run GPU `to_bits()` determinism.

### Fallback and Refusal Rules

- **Deterministic silent fallback to unfused ops:** Whenever `exec_mode != ExecMode::Fast`, `device != Device::Gpu`,
  `force_no_fast_fusion(true)`, `T != 1` (for `ShortConv`), `rows > 16` or `!fast_fusion_caps().1` or
  `out.dtype() != x.dtype()` (for `FastAddRmsNorm`), or `n_group != 1 || !sigmoid_routing || E > 512 || top_k > 16` (for
  MoE routing/combine), the builders compose the existing unfused `Array` ops with zero error.
- **Pinned errors:**
  - CPU evaluation (`Error::Unsupported`):
    - `"FastLfm2ShortConv is GPU-only (ExecMode::Fast)"`
    - `"FastAddRmsNorm is GPU-only (ExecMode::Fast)"`
    - `"FastMoeRouteV3TopK is GPU-only (ExecMode::Fast)"`
    - `"FastMoeCombineSigmoid is GPU-only (ExecMode::Fast)"`
  - Reverse-mode autodiff (`Error::Unsupported`): `"autodiff requires ExecMode::Exact (T2)"`.
  - Encoder threadgroup-capacity double-check (`Error::Internal`):
    `"fused norm pair on a pipeline under 1024 threads (refused at op construction)"`.
