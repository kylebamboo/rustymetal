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
prefill and the contiguous cache rules apply as they do there. `Config::num_layers` and the
contiguous cache's layer count are the block count (48 on LFM2-8B-A1B). Attention blocks hold K/V
and conv blocks hold recurrent state.

`serve --paged-kv` supports LFM2 and LFM2-MoE with uniform full-causal attention blocks. The paged
forward keeps F32 residuals, uses a compact pool for attention blocks, and stages each sequence's
ShortConv state at its original block index. Active LoRA adapters and residual steering are
refused. Prefix reuse requires the complete cached recurrent anchor. See
[hybrid recurrent paging](fp-contract/kvcache.md#hybrid-recurrent-paging).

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
`Unsupported` error naming "LFM2"): LoRA / IA3 adapters and fine-tuning, attached residual steering,
`forward_tapped`, `pre_mlp_states_at`, `excise`, speculative decoding (`--draft-model`, n-gram lookup) and context shift (the conv state keeps no per-step snapshots).
`lfm2` (dense) is tested on a synthetic file only; no real dense LFM2 file has been run.

The read-only `hidden_states_at` and `hidden_states_at_exact` APIs capture the
Exact post-mixer or post-FFN residual by expanded block index. Exact WSP probes
and float edits include the ShortConv output projection and eligible resident
routed-expert downs with opt-in. See the
[Nemotron-H and LFM2 WSP contract](FP_CONTRACT_WSP.md#51-nemotron-h-and-lfm2-exact-probes-and-residual-taps).

## 2. Tokenizer and chat template

`tokenizer.ggml.model = gpt2`, `pre = lfm2`: the Llama 3 pre-tokenizer with whole-token merge matching, a BOS prefix
(`add_bos_token`). The ids equal llama.cpp's on 40 corpus strings (`tests/lfm2/template.rs`, ignored, `RUSTYMETAL_LFM2_VOCAB`).

The real template (Liquid AI's LFM Open License, not committed) is ChatML with a BOS prefix, the system turn extended
by `<|tool_list_start|>[tool, ...]<|tool_list_end|>` when tools are given, tool results wrapped in
`<|tool_response_start|>` / `<|tool_response_end|>`, and non-string content written as JSON. It renders no assistant
tool calls. The committed stand-in (`tests/fixtures/lfm2_chat_template.jinja`, our own wording, 12 cases) renders byte for
byte as Python jinja2 (`scripts/gen_template_fixtures.py synthetic`), and the real one is checked locally against jinja2
(`... local --lfm2`, `tests/real_template_local.rs`, goldens git-ignored; 12 of 12 identical).

The model writes its calls as `<|tool_call_start|>[fn(arg=value, ...)]<|tool_call_end|>` (Pythonic). `serve` detects
`ToolFamily::Lfm2` from `<|tool_call_start|>` + `<|tool_call_end|>` or `<|tool_list_start|>` (`serve/tools.rs`,
`serve/tools/lfm2.rs`), parses single and parallel calls with Python literal values (single/double/triple-quoted strings
with escapes, numbers, `True`/`False`/`None`, lists/tuples, dicts), falls back malformed regions to plain content,
inlines assistant `tool_calls` when rendering LFM2 templates (which ignore `turn.tool_calls`), round-trips tool results
via `<|tool_response_start|>...<|tool_response_end|>`, and compiles strict/auto/named Pythonic tool-call grammars
(`docs/SERVE_TOOLS.md`).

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
`ExecMode::Fast` on `Device::Gpu` (when `!force_no_fast_fusion`), three Fast-tier fusions collapse decode and prefill
dispatch and barrier overhead while preserving Tier T0 (`0-ULP` repeat-run `to_bits()` determinism on the same chip and OS,
fixed reduction trees, ascending loops, no atomics).

**Cross-model reach:** `Prim::FastLfm2ShortConv` is LFM2-specific (`src/lfm2.rs`, `T >= 1` decode and prefill, any input float
dtype with `F32` internal state/conv), whereas the other
two fusions live in shared modules and therefore fire under `ExecMode::Fast` on every model meeting their static guards:
- `Prim::FastMoeRouteV3TopK` + `Prim::FastMoeCombineSigmoid` live in shared `SparseMoe` (`src/moe/layer.rs`), firing on any
  model that uses sigmoid `route_v3` with `n_group == 1, 1 <= top_k <= 16, top_k <= E <= 512` (including LFM2-MoE,
  Nemotron-H, MiniCPM5-MoE, Kimi-Linear, and qualifying DeepSeek-V3 / GLM-5 configs) across `F32`, `BF16`, and `F16`
  activations with matching or `F32` router logits (`(logits_dt, y_dt)` in
  `{f32/f32, bf16/bf16, f16/f16, f32/bf16, f32/f16}`).
- `Prim::FastAddRmsNorm` lives in shared `src/nemotron_h/forward.rs`, firing across all Nemotron-H-family block loops
  (including LFM2 and LFM2-MoE) for `rows = B * T <= 16` — covering both single-token decode (`T == 1`) and short prefill /
  multi-token steps up to 16 rows.

1. **`Prim::FastLfm2ShortConv` (`t1_lfm2_shortconv_decode` for `T == 1`, `t1_lfm2_shortconv_prefill` for `T >= 2`, `msl/fast/shortconv_t1.metal`, `Domain::FastAttn`):**
   - **Trigger:** The model passes its effective matmul mode. `ShortConv::forward` requires
     `MatmulImpl::Fast`, GPU, Fast fusion enabled, `B > 0`, `T >= 1`, `D > 0`, `K >= 2`, and
     `B * (T + K - 1) * D <= u32::MAX`. It requires `F32` `past` shaped `[B, K - 1, D]` and
     uses the layer’s `F32` `conv_w` (for any input `h.dtype()` — `in_proj` output is widened to `F32` before shortconv and `y` is cast back via
     `y.try_astype(h.dtype())` before `out_proj`; distinct from Inkling 2's `Prim::FastShortConv`).
   - **Schedule:** Reads `(proj [B, T, 3*D], past [B, K-1, D], conv_w [D, K])` (`F32`) and writes one distinct packed
     `[B * (T + K - 1), D]` `F32` buffer (zero aliasing on `past`): rows `0..B*T` hold `y [B, T, D]`, rows
     `B*T..B*(T+K-1)` hold `next [B, K-1, D]`, taken as zero-copy row-major slices.
     - For `T == 1`, `t1_lfm2_shortconv_decode` runs untouched: the `K - 2` shifted history rows of `next` are raw 32-bit
       `uint` copies of `past[:, 1..K-1, :]`, the newest state row is `bx = R(b * x)` (with bit-level canonical quiet NaN
       `0x7fc00000` via `t1_lfm2_canon_f32`), and the conv output accumulates `acc = sum_{j=0}^{K-1} tap_j * conv_w[d, j]`
       in ascending tap order `j = 0..K-1` followed by `y = t1_lfm2_canon_f32(c * acc)`.
     - For `T >= 2`, `t1_lfm2_shortconv_prefill` compiles under `#pragma METAL fp math_mode(safe)` +
       `#pragma METAL fp contract(off)` (scoped strictly to `t1_lfm2_shortconv_prefill`, leaving `t1_lfm2_shortconv_decode`
       and all other `Domain::FastAttn` kernels untouched) and dispatches a 2-D tiled `(C_TILE = 32, T_CHUNK = 64)` grid
       `(ceil(D / 32), ceil(T / 64), B)` with `256` threads `(32, 8, 1)` per threadgroup. For `K <= MAX_K_LOCAL (8)`, each
       threadgroup cooperatively loads `conv_w` (`K × 32`) and stages `n_t + (K - 1)` pre-gated
       `bx = t1_lfm2_canon_f32(b * x)` (or `past` for `ti + j < K - 1`) into `threadgroup float` SRAM once per tile; for
       `K > 8`, it falls back to direct global reads in the same ascending tap order `j = 0..K-1`, with separate IEEE-754
       product and sum rounding (`acc = acc + (tap_j * w_j)`). Both paths initialize `acc` from
       the tap-0 product, then add taps `1..K` in order and canonicalize NaNs in the final `c * acc`. The final `t_chunk` writes the trailing `K - 1` rows of
       `[past; bx]` to the `next` region of `OUT`, using raw 32-bit `uint` copy from `past` whenever `T < K - 1` borrows
       rows from `past` and `t1_lfm2_canon_f32(b * x)` for rows sourced from `bx`. In `ShortConv::forward`, `next` is
       detached on prefill (`t > 1`) via `next.try_copy()?` (bit-exact `copy_strided_b32`) so `LinearState::conv` keeps
       `O(1)` `B * (K - 1) * D` storage (`16 KiB` per layer at batch size 1 on LFM2-8B-A1B) rather than pinning the `[B * (T + K - 1), D]`
       packed prefill buffer in `KvCache` or `RadixPrefixCache`; `t == 1` decode keeps the zero-copy view untouched.
   - **Tolerance class:** Persistent state `next` (`uint` copy rows from `past` and `bx = t1_lfm2_canon_f32(b * x)`) is
     **`0-ULP` bit-identical (`to_bits()`)** to the unfused graph (`part(0) * part(2)` + `concatenate` + `slice`) across all
     `T >= 1` (including `T < K - 1` partial-past shift).
     - For `T >= 2` (`t1_lfm2_shortconv_prefill`), with identical `proj`, `past`, and `conv_w`,
       `math_mode(safe)` + `contract(off)` matches Tier T2 `conv_of_rows` +
       `c * conv` at **`0-ULP` bit-exact (`to_bits()`)** (including `-0.0`, `±Inf`, intermediate overflow, and canonical quiet
       NaN `0x7fc00000`), with `0-ULP` repeat-run GPU `to_bits()` determinism.
     - For `T == 1` (`t1_lfm2_shortconv_decode`), the kernel stays **`0-ULP`** bit-identical to prior
       `t1_lfm2_shortconv_decode`. Because it compiles under `msl/fast/` `math_mode(fast)` + `fp contract(on)` (allowing FMA
       contraction of `tap_j * w_j + acc`), `T == 1` `y` does **not** claim `0-ULP` vs `conv_of_rows`: on non-cancelling
       inputs `y` stays within **`<= 4 ULP`** (`f32`; under near-exact tap cancellation,
       `|y - y_ref| <= 4 * 2^-23 * |c| * sum_j |tap_j * w_j|`), with `0-ULP` repeat-run GPU `to_bits()` determinism.
2. **`Prim::FastMoeRouteV3TopK` + `Prim::FastMoeCombineSigmoid` (`t1_moe_route_v3_topk_<lt>` + `t1_moe_combine_sigmoid_<lt>_<dt>`, `msl/fast/moe_route_t1.metal`, `Domain::FastMoe`):**
   - **Trigger:** `ExecMode::Fast && Device::Gpu && !force_no_fast_fusion && n_group == 1 && sigmoid_routing && 1 <= top_k <= 16 && top_k <= E <= 512` for float activations `dt in {F32, BF16, F16}` with `logits.dtype() in {dt, F32}` (and `F32` `exp_probs_b` when present), shared across `SparseMoe` callers.
   - **Schedule:** `t1_moe_route_v3_topk` (one 32-lane simdgroup per token row, 0 SRAM, 0 barriers) evaluates
     `s[e] = 1.0f / (1.0f + precise::exp(-f32(logits[e])))` (never `fast::exp`), `sel[e] = s[e] + bias[e]` in `f32`,
     selects the `top_k` entries first under `(desc_key(sel[e]), e)` (flushed subnormals, `-0 == +0`, ascending expert-ID
     tie-break, NaN last), and emits `idx: U32 [T, top_k]` sorted in **ascending expert-ID order**.
     `t1_moe_combine_sigmoid` recomputes `s_j = 1.0f / (1.0f + precise::exp(-f32(logits[idx[j]])))` in registers (0
     intermediate `w` buffer; `idx[j] >= E` or `NaN` selected logit yields canonical quiet NaN: `0x7fc00000` in `f32`,
     `0x7fc0` in `bf16`, `0x7e00` in `f16`), reduces `sum` with the 32-lane XOR butterfly of `sum_axes(-1)` (`offsets 16,
     8, 4, 2, 1`), divides by `sum + 1e-20f` when `norm_topk_prob`, multiplies by `routed_scaling_factor` only when
     `!= 1.0f` (skipped at `1.0f`), rounds `w_j` once to the activation dtype, and accumulates
     `acc = fma(w_j, f32(y[j, d]), acc)` from `+0.0f` in ascending slot order `j = 0..top_k - 1` (matching
     `reference::linalg::dot_chain`).
   - **Tolerance class:** Because `Domain::FastMoe` does not link `math.metal`, `precise::exp` does not claim `0-ULP`
     against owned `exp_f32`. When expert selection margins exceed `precise::exp` last-bit rounding (`> 1e-5`, or on exact
     ties), `idx` is exact (`to_bits()`) against `route_v3`. For `f32/f32`, the combined output is within **`<= 8 ULP`** on
     non-cancelling rows (`|out - out_ref| <= 8 * 2^-23 * max(sum_j |w_j * y[j, d]|, max(|out|, |out_ref|))` under slot
     cancellation). For `bf16` (`bf16/bf16`, `f32/bf16`) and `f16` (`f16/f16`, `f32/f16`), the combined output satisfies
     the measured relative bounds **`|out - out_ref| <= 3 * 2^-8 * max(|out|, |out_ref|)`** in `bf16` and
     **`|out - out_ref| <= 3 * 2^-11 * max(|out|, |out_ref|) + 2 * 2^-24`** in `f16` on non-cancelling rows (replacing
     `max(|out|, |out_ref|)` with `max(sum_j |w_j * y[j, d]|, max(|out|, |out_ref|))` under signed slot cancellation;
     `2 * 2^-24` accounts for `f16` subnormal spacing), with `0-ULP` repeat-run GPU `to_bits()` determinism.
3. **`Prim::FastAddRmsNorm` (`t1_attn_add_rms_norm_<dt>_<wt>`, `msl/fast/norm_t1.metal`, `Domain::FastAttn`):**
   - **Trigger:** `ExecMode::Fast && Device::Gpu && !force_no_fast_fusion && rows <= 16 && fast_fusion_caps().1 && out.dtype() == x.dtype()` (norm weight in `x.dtype()` or `F32`). Wired across the `N - 1` inter-block boundaries of
     shared `nemotron_h/forward.rs` for `rows = B * T <= 16` (both single-token decode and short prefill; 47 boundaries on
     48-block LFM2-8B-A1B; the trailing `token_embd_norm` outside the loop is unfused).
   - **Schedule & tolerance class:** One 1024-thread threadgroup per row writes `[2, rows, n]`: plane `[0]` is
     `s = R(x + out)`, **`0-ULP` bit-identical (`to_bits()`)** to unfused `x + out` across `f32`, `bf16`, and `f16`; plane
     `[1]` is `h = R(rms_norm(s, w, eps))` reduced over the 1024-thread `t1_norm_tg_sum` tree, bounded within **`<= 8 ULP`**
     on normal `f32` outputs and within the measured relative bounds **`|h - h_ref| <= 3 * 2^-8 * max(|h|, |h_ref|)`** in
     `bf16` and **`|h - h_ref| <= 3 * 2^-11 * max(|h|, |h_ref|)`** in `f16` against the unfused 256-thread `RmsNorm`.
     Across a 300-step teacher-forced rollout, fused `ExecMode::Fast` stays within `mean KL < 1e-4, max KL < 1e-2` vs
     unfused `ExecMode::Fast` and `mean KL < 1e-3` vs `ExecMode::Exact`, with `0-ULP` repeat-run GPU `to_bits()`
     determinism.

### Fallback and Refusal Rules

- **Deterministic silent fallback to unfused ops:** In the model and layer callers (`lfm2.rs`, `nemotron_h/forward.rs`,
  `moe/layer.rs`), the layer uses the unfused graph when the corresponding fusion guards fail.
  For `ShortConv`, the full guard is in §5.1. For the norm pair, model fallback includes
  `rows > 16`, `!fast_fusion_caps().1`, or `out.dtype() != x.dtype()`. The norm builder also falls
  back for a non-GPU device, more than 16 rows, or missing threadgroup capacity. MoE routing/combine
  fallback includes `n_group != 1 || !sigmoid_routing || E > 512 || top_k > 16`. The unfused operations still validate their own inputs.
- **Direct builder validation (`Error::InvalidArgument`):** Direct calls to `Array::try_fast_add_rms_norm` return
  `Error::InvalidArgument` on mismatched shape, device, or dtype (including `out.dtype() != self.dtype()` or a weight dtype
  other than `self.dtype()` / `Dtype::F32`) rather than implicitly casting; direct calls to `try_fast_lfm2_shortconv`,
  `try_fast_moe_route_v3_topk`, and `try_fast_moe_combine_sigmoid` likewise return `Error::InvalidArgument` on invalid
  shapes or dtypes.
- **Pinned errors:**
  - CPU evaluation (`Error::Unsupported`):
    - `"FastLfm2ShortConv is GPU-only (ExecMode::Fast)"`
    - `"FastAddRmsNorm is GPU-only (ExecMode::Fast)"`
    - `"FastMoeRouteV3TopK is GPU-only (ExecMode::Fast)"`
    - `"FastMoeCombineSigmoid is GPU-only (ExecMode::Fast)"`
  - Reverse-mode autodiff (`Error::Unsupported`): `"autodiff requires ExecMode::Exact (T2)"`.
  - Encoder threadgroup-capacity double-check (`Error::Internal`):
    `"fused norm pair on a pipeline under 1024 threads (refused at op construction)"`.
