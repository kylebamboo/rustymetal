# Floating-Point Contract: Gemma 4 (`gemma4`)

This companion contract specifies the exact floating-point, schedule, and tokenizer semantics of
**Gemma 4** (`general.architecture = "gemma4"`, including dense checkpoints such as
`gemma-4-31B-it`, parallel Dense + 128-expert MoE checkpoints such as `gemma-4-26B-A4B-it`,
KV-sharing Per-Layer Embedding (PLE) checkpoints such as `gemma-4-E4B-it` and `gemma-4-E2B-it`,
plus community fine-tunes sharing the `gemma4` GGUF architecture, and Hugging Face `model_type =
"gemma4"` / `"gemma4_text"` multi-shard dense BF16 safetensors checkpoints — §2.4) for inference and
LoRA / QLoRA fine-tuning. Exact mode inherits Tier-2 (`Device::Gpu == Device::Cpu`, 0-ULP) from
[FP_CONTRACT.md](FP_CONTRACT.md) and the owned `tanh_f32` / `softcap_f32` transcendentals from
[FP_CONTRACT_INKLING2.md](FP_CONTRACT_INKLING2.md); no Metal math-library transcendentals are used.
The T2 MoE decode node `Prim::GatherGgufGeglu` runs `rx_geglu_f32` (§1) inside the fused gate + up
kernels of `gguf_moe.metal`. The Fast bucketed GGUF MoE QMV activation kernel in
`fast/moe_bucket_qmv_t1.metal` selects GeGLU with `aux == 1`. Under `ExecMode::Fast`,
`fast/flash_attn_t1.metal` and `fast/flash_attn_wide_t1.metal` (prefill) and the split-K decode kernels
also run the `d = 512` global layers (§2.3).

The Fast `t1_moe_gguf_q40_{qmv,act}` kernels (`msl/fast/moe_q40_t1.metal`) use one lane per 32-element
block and compute `d * sum((q - 8) * x)` per block. The high-nibble unpack
`fma(float4(as_type<uchar4>(q[w] & 0xf0f0f0f0u)), 0.0625f, -8.0f)` exactly computes `q - 8`.
Plain and expert-bias QMV use the same schedule rule. The pair `(NR, NSG)` is `(4, 2)` when
`N >= 2048 && K <= 1024`, `(2, 4)` when `N >= 2048 && K > 1024`, and `(2, 2)` otherwise.
Each schedule uses the same per-simdgroup sum, followed by the optional bias add in `f32`
before output conversion. Fused `t1_moe_gguf_q40_act` uses fixed `(2, 4)`. The pair-interleaved
path requires unbucketed dispatch, `rows < 32`, `K % 32 == 0`, `aux <= 1`, unit activation column stride, and an
activation offset divisible by four elements. Token and slot strides must each be divisible
by four elements when their respective axis has more than one entry. The
[MoE bucket predicate](fp-contract/moe.md#fast-mm16-and-fused-mm16_act-prefill-t1-only)
uses the active T1 threshold.

Eligible Fast GGUF MoE prefill uses `Prim::FastMoePermGguf` in the single-slot and
batched model paths. It stages the routed inputs in bucket order, applies GeGLU to the
F32 gate sum, multiplies by the F32 up sum and stores the activation once in half.
The weighted combine multiplies the route weight by `down_exps_scale[e]` in F32 before
its FMA and passes the combined result to `post_ffw_norm_2`. The permuted path uses
the usual post-FFN norms on the resulting branch output.
[Permuted MoE contract](fp-contract/moe.md#fast-permuted-x_perm---a_perm---y_perm---inv_perm-combine-t1-only)

Other Gemma 4 Fast kernels include `Prim::FastMoeRouteSoftmax` (`msl/fast/moe_route_t1.metal`, 1 SG/row,
`E <= 512, top_k <= 16`, `precise::exp`, `t1_route_desc_key`, ascending IDs, exact RNE store),
`Prim::FastMoeCombineRmsNorm` (folds `down_exps_scale`, `combine` and `post_ffw_norm_2`; `e >= E` yields a canonical
quiet NaN), `Prim::FastGemma4PostAttnNorms` (computes `u`, `h_mlp`, `h2` and the `f32` router input in one dispatch),
`Prim::FastGemma4PostFfnNorms` (fuses `post_ffw_norm_1`, optional fused MoE `down_exps_scale` + `combine` + `post_ffw_norm_2`
with `f32` accumulation and `e >= E` canonical quiet NaN propagation, `add(y2)`, `post_ffn_norm`, `add(u)`, optional
`layer_output_scale`, and optional next-layer `input_norm` with exact `T`-rounding at every boundary; all three Gemma 4
fused norm ops apply up to `FAST_GEMMA4_NORM_MAX_ROWS = 4096` rows, covering both `tg64` decode and `pp512` prefill
chunks while keeping `FAST_NORM_PAIR_MAX_ROWS = 16` unchanged for other architectures), and direct-write (`splits == 1`) +
16-key split floor (`D == 512 && rows <= 16`) on Split-K FlashDecoding;
the numerics of these fusions are in [MUSE_DECODE_FUSION.md](MUSE_DECODE_FUSION.md) and are not a T2 guarantee.

---

## 1. Owned `gelu_tanh_f32` and `geglu_f32`

Gemma 4 feed-forward blocks (both dense and routed MoE experts) use the `tanh`-approximated GeGLU
activation (`LLM_FFN_GELU` in `llama.cpp`). With `f32` constants:

- $a = \text{GELU\_COEF\_A} = 0.044715_{\text{f32}}$
- $c = \text{SQRT\_2\_OVER\_PI} = 0.7978846_{\text{f32}}$ (`0x3f4c422a`)

and every `+` / `*` evaluated as a separate IEEE-754 RNE + FTZ/DAZ operation (`reference::ops::{add,
mul}`, no contraction):

$$\mathrm{poly}(x) = 1.0 + a \cdot (x \cdot x)$$
$$\mathrm{arg}(x) = (c \cdot x) \cdot \mathrm{poly}(x)$$
$$\mathrm{gelu\_tanh\_f32}(x) = (0.5 \cdot x) \cdot \bigl(1.0 + \mathrm{tanh\_f32}(\mathrm{arg}(x))\bigr)$$

where $\mathrm{tanh\_f32}$ is the owned Cephes polynomial / `exp_f32` rational evaluation defined
in [FP_CONTRACT_INKLING2.md](FP_CONTRACT_INKLING2.md) §1. For gate $g \in \mathrm{dt}$ and up-projection
$u \in \mathrm{dt}$:

$$\mathrm{geglu}(g, u) = R_{\mathrm{dt}}\!\bigl(\mathrm{gelu\_tanh\_f32}(\text{f32}(g)) \cdot \text{f32}(u)\bigr)$$

The explicit [GeGLU VJP](FP_CONTRACT_GRAD_CHECKPOINT.md#3-explicit-geglu-vjp)
replays this graph in backward. At extreme gates such as `|g| = 2^65`, `x * x`
overflows in the GELU polynomial and the argument multiply can produce
`0 * +inf = NaN` in backward.

---

## 2. Heterogeneous 5:1 SWA / Global Attention & Proportional RoPE

Let $D$ be `embedding_length`, $L$ be `block_count`, $H$ be `attention.head_count`, $W$ be
`attention.sliding_window` (`1024`), and $\varepsilon = \text{f32}(\text{layer\_norm\_rms\_epsilon})$
(`1e-6`).

### 2.1 KV-Sharing Topology, Donor Resolution, and Per-Layer Geometry

- Fused `blk.{i}.attn_qkv.weight` is refused fail-closed with `Error::Unsupported`.
- Let $N_{\mathrm{shared}} = \text{num\_kv\_shared\_layers}$ (`gemma4.attention.shared_kv_layers`,
  default `0`, e.g. `18` on `E4B`, `20` on `E2B`, `0` on `26B`/`31B`). Loaders require
  $0 \le N_{\mathrm{shared}} < L$ (`Error::Format`, **R1**) and define
  $\mathrm{first\_kv\_shared} = L - N_{\mathrm{shared}}$.
  - Layers $i \in [0, \mathrm{first\_kv\_shared})$ are **donor** layers; `KvCache` allocates
    exactly $\mathrm{first\_kv\_shared}$ cache slots (`LlamaModel::cache_layers()`, zero aliased
    clones).
  - Layers $i \in [\mathrm{first\_kv\_shared}, L)$ are **shared-KV** layers (`has_k_proj = false`,
    `has_v_proj = false`, `[Q]`-only projection). Each resolves its same-kind donor
    $r_i = \max\{\, k < \mathrm{first\_kv\_shared} \mid \mathrm{is\_swa}[k] = \mathrm{is\_swa}[i] \,\}$,
    failing closed (`Error::Format`, **R2**) if no non-shared donor of that attention kind exists.
- Per-layer $\mathrm{is\_swa}[i]$ ($i \in [0, L)$) is read from
  `attention.sliding_window_pattern` (`[true, true, true, true, true, false, ...]` 5:1 cycle).
- Per-layer head dimension and KV head count:
  - $d_i = \text{attention.key\_length\_swa}$ (`256`) if $\mathrm{is\_swa}[i]$ else
    $\text{attention.key\_length}$ (`512`), requiring `value_length[_swa] == key_length[_swa]`.
  - Donor layers $i < \mathrm{first\_kv\_shared}$ require $H_{kv, i} > 0$ and homogeneous
    `head_count_kv` across all donors of the same attention kind (`sliding` vs `global`, **R3**).
    Shared layers $i \ge \mathrm{first\_kv\_shared}$ inherit $H_{kv, r_i}$ (GGUF allows
    `head_count_kv[i] == 0` on shared layers and refuses any positive $H_{kv, i} \ne H_{kv, r_i}$
    with **R3**).
- Tensor-presence-driven GGUF $\mathrm{has\_v\_proj}_i$ (matching §2.3):
  - Shared layers $i \ge \mathrm{first\_kv\_shared}$ construct `[Q]`-only projections without
    probing `attn_k`, `attn_v`, or `attn_k_norm`.
  - SWA donors ($i < \mathrm{first\_kv\_shared} \land \mathrm{is\_swa}[i]$) require
    `blk.{i}.attn_v.weight` (`Error::Format`, **R16**; never alias $V = K$ on SWA).
  - Global donors ($i < \mathrm{first\_kv\_shared} \land \neg\mathrm{is\_swa}[i]$) enforce
    all-or-none uniformity for `blk.{i}.attn_v.weight` across all global donors (`Error::Format`,
    **R17**): all-present when `attention_k_eq_v = false` (`E4B`/`E2B`), or all-absent ($v_0 = k_0$)
    when `attention_k_eq_v = true` (`26B`/`31B`).

### 2.2 Embedding Scale

Token embeddings are multiplied by $\sqrt{D}$ immediately after lookup:

$$x^{(0)} = R_{\mathrm{dt}}\!\bigl(\text{f32}(\mathrm{embed}(\text{tokens})) \cdot \sqrt{\text{f32}(D)}\bigr)$$

### 2.3 Per-Layer Attention, `k_eq_v`, Parameterless V-Norm, and `scale = 1.0`

Eligible Fast GPU layers fuse per-head normalization, RoPE, and the head-major transpose at `T >= 2`.
Single-token forwards use the unfused preparation path.
Non-shared layers run the Q/K/V variant with parameterless V RMSNorm, including when the raw K
projection also supplies V. Shared-KV layers run the Q-only variant and read K/V from their donor.
Pre-MLP probes use the unfused preparation path.
[QKV fusion contract](fp-contract/attention.md#fast-qkv-rmsnorm-rope-and-transpose)

Given block input $x^{(i)} \in \mathrm{dt}^{[B, T, D]}$:

1. **Pre-attention norm**: $h = \mathrm{rms\_norm}(x^{(i)}, w_{\mathrm{attn\_norm}, i}, \varepsilon)$.
2. **Q/K/V projections with `k_eq_v` fallback**:
   - $q_0 = \mathcal{L}_{Q, i}(h) \in \mathrm{dt}^{[B, T, H \cdot d_i]}$
   - $k_0 = \mathcal{L}_{K, i}(h) \in \mathrm{dt}^{[B, T, H_{kv, i} \cdot d_i]}$
   - If `blk.{i}.attn_v.weight` is present ($\mathrm{has\_v\_proj}_i = \text{true}$, SWA layers),
     $v_0 = \mathcal{L}_{V, i}(h)$; otherwise (`k_eq_v` global layers), $v_0 = k_0$ (raw pre-norm,
     pre-RoPE $K$ projection).
3. **QK-norm and parameterless V-norm** (over head axis $d_i$):
   $$q_1 = \mathrm{rms\_norm}(q_0, w_{q\_\mathrm{norm}, i}, \varepsilon), \quad
     k_1 = \mathrm{rms\_norm}(k_0, w_{k\_\mathrm{norm}, i}, \varepsilon), \quad
     v_1 = \mathrm{rms\_norm}(v_0, \mathbf{1}_{d_i}, \varepsilon)$$
4. **Split-half (NeoX) RoPE (`traditional = false`)**:
   - If $\mathrm{is\_swa}[i]$: standard split-half RoPE over $d_i$ features with base
     $\theta_{\mathrm{swa}}$ (`rope.freq_base_swa`, `10000.0`).
   - If $\neg \mathrm{is\_swa}[i]$: proportional split-half RoPE over $d_i$ features with base
     $\theta_{\mathrm{global}}$ (`rope.freq_base`, `1000000.0`) and optional `rope_freqs.weight`
     (`F32 [d_i / 2]`), dividing `inv_freq[m]` in `f64` by `f64(rope_freqs[m])` (`+inf` maps to
     `0.0`; `1e30` divides directly in `f64` and flushes `sin` to `+0.0`).
5. **Unit-scale causal / SWA attention (`scale = 1.0_f32`)**:
   `attn_q_norm` absorbs query scaling, so SDPA uses $s = 1.0_{\text{f32}}$ and mask
   `AttnMask::Causal { offset, window: w_i }` ($w_i = W$ if $\mathrm{is\_swa}[i]$ else $0$).
   - Per-layer $0 < d_i \le 512$ evaluates directly via `Prim::Attention` (`attention.metal`,
     `RX_ATTN_MAX_D = 512`), reading 16-bit `BF16` / `F16` KV cache buffers in place without `F32`
     widening copies (0-ULP bit-identical to `reference::attention::attention_row`, and natively
     differentiable through `grad::unfused_attention`).
   - Cached SWA donor slots use [model-defined SWA rings](fp-contract/kvcache.md#model-defined-swa-rings).
     Exact gathers logical K/V from the 256-aligned start, filling evicted rows in that interval
     with masked `+0.0` K/V to preserve reduction-tree lane placement. The 0-ULP comparison with
     a full-history Exact scan assumes finite evicted K/V and non-overflowing masked-score
     arithmetic. The full-history reference computes `Q·K` before the mask and accumulates
     `P·V` across all softmax entries. A masked NaN, infinity, or overflowing score can therefore
     change the full-history result. T2 Flash slices at the 128-aligned start before wrap and uses
     the ring layout with absolute positions after wrap. Global slots retain full K/V, or use
     [sealed Block-H64 global KV](fp-contract/kvcache.md#sealed-block-h64-global-kv) when a sealed
     `--kv-quant` mode (`tq4`, `auto`, or — on independent-K/V `has_v_proj = true` checkpoints only —
     `tq-k4v2` / `tq-k3v2`) is selected (SWA donor rings stay
     lossless 16-bit; batched `B > 1` falls back to per-slot forwards; `--kv-window`, non-sealed
     `--kv-quant`, and non-empty vision `img_spans` (`ERR_VISION_NONCAUSAL`, checked before append
     in `gemma4/kv.rs`) stay refused). When global layers share `K=V` (`!has_v_proj`),
     `KvModelTopology` classifies them as `SharedKeQV`, so `resolve_kv_at_load` refuses explicit
     2-bit value presets (`tq-k4v2`/`tq-k3v2`) fail-closed and `--kv-quant auto` uses
     `solve_auto_kv_conservative` (`none` or `SealedTq4` only). On Fast GPU `k_eq_v` global layers (`!has_v_proj`,
     `attention_factor == 1.0`, empty `img_spans`, `dyadic_sparse == None`) with `KvQuant::SealedTq4`
     and H64-aligned proportional RoPE, donor and shared layers use the shared-plane sealed layout
     (`keqv::try_append` / `keqv::attend_donor`: `d + 2 * half` packed channels — `640` vs `1024` at
     `D = 512, half = 64` — multiplying Q by `k_norm` weight in F32 on shared unrotated channels);
     Exact mode, asymmetric codecs, sparse routing, and misaligned rotary segments stay on
     independent K/V planes.
   - A whole-image prefill chunk can exceed the ring's text-chunk cap. SWA donor attention and
     its shared layers use temporary K/V covering the image before the cache commits the suffix.
   - The runtime KV estimate sizes the donor rings and global stores separately. For
     `rows` it reports global backing when any global donors exist, and ring backing
     otherwise. It sums residency, growth and checkpoint costs across both groups
     and takes the larger transient and attention scratch estimate for each field.
     [Model-defined SWA memory estimates](fp-contract/kvcache.md#model-defined-swa-memory-estimates)
   - On eligible unquantised Fast GPU calls, head dimensions 256 and 512 can use split-K
     FlashDecoding through 15 query rows and T1 prefill from 16 rows. At 16 rows, dispatch can
     still choose split-K for low prefill occupancy. These schedules are outside the T2 Exact
     parity guarantee. [Fast flash dispatch](FP_CONTRACT.md#dual-mode-execution-policy-execmodefast-vs-execmodeexact)
6. **Output projection, post-attention norm, and residual**:
   $$u = R_{\mathrm{dt}}\!\left(x^{(i)} + \mathrm{rms\_norm}\bigl(\mathcal{L}_{O, i}(a),\, w_{\mathrm{post\_attn\_norm}, i},\, \varepsilon\bigr)\right)$$

### 2.4 Hugging Face BF16 SafeTensors Loader (`model_type = "gemma4" | "gemma4_text"`)

1. **Dispatch and zero-copy mapping.** `LlamaModel::load` inspects the raw `config.json` root: when
   the root `model_type` or `text_config.model_type` is `"gemma4"` or `"gemma4_text"`, it opens the
   checkpoint with `Weights::open_dir` (honouring `model.safetensors.index.json` `weight_map`
   multi-shard files, else `model.safetensors` / `model*.safetensors`) and calls
   `gemma4::safetensors::load`; other architectures take the generic dense path. Every tensor is
   read through a `FileImage` mapped window (`docs/MAPPED_WEIGHTS.md`) and retained in its stored
   dtype (`BF16` / `F32`) as a zero-copy view (`Array::is_mapped_weight` unwraps `Prim::View`
   chains to the mapped storage). `SafeTensors::open` prints exactly
   `warning: {path}: safetensors weights are not mapped (unpadded header, no window fit, or --no-mmap); copied into anonymous memory instead of viewed zero-copy`
   to stderr and falls back to copying when the header cannot be mapped.
2. **8 GiB mapped-window cap and host-only PLE window barriers.** `filemap::window_cap` caps a
   single mapped window at `2 · (2^32 − 1)` bytes page-rounded (~8 GiB). BF16/F16 element indexing
   uses `esize = 2`, so offsets past 8 GiB remain representable in `u32` element units
   (`view_at(esize = 2)` stays valid; `docs/MAPPED_WEIGHTS.md`). Host-only Per-Layer Embedding
   tables (`{p}embed_tokens_per_layer.weight` in safetensors, `per_layer_token_embd.weight` in GGUF;
   `5.250 GiB` on `E4B`, `4.375 GiB` on `E2B`) are registered as **window barriers** in
   `filemap::plan_windows`, carving interior pages `[align_up(b), align_down(e))` out of Metal
   `Storage::from_mapped_file` windows so the PLE table adds `0 B` of Metal `MTLBuffer` allocation
   and is demand-paged strictly on the host via `PleTable` (`ReadOnlyMap`). When `mmap` is
   requested (`map_weight_files() == true`) but unavailable, `PleTable` prints
   `warning: {path}: PLE table mmap unavailable; reading {bytes} bytes into host memory` (**W1**)
   to stderr and reads the table slice once into host memory.
3. **Config keys (`text_config`, falling back to the root).** `hidden_size`, `num_hidden_layers`,
   `num_attention_heads`, `num_key_value_heads` (default `num_attention_heads`), `head_dim` (SWA
   head dim; default `hidden_size / num_attention_heads`), `global_head_dim` (default 512; both must
   be positive, even and `<= 512`), `intermediate_size`, `vocab_size`, `rms_norm_eps` (default
   `1e-6`), `sliding_window` (default 512), `tie_word_embeddings`, `final_logit_softcapping`
   (default `0.0`, i.e. off), `hidden_activation` / `hidden_act` (only `gelu_pytorch_tanh`),
   `layer_types`, `rope_parameters`, `attention_k_eq_v`, `num_global_key_value_heads`,
   `num_kv_shared_layers` (default `0`), `use_double_wide_mlp` (default `false`),
   `hidden_size_per_layer_input` (default `0`), `vocab_size_per_layer_input` (default `vocab_size`
   when `hidden_size_per_layer_input > 0`), `enable_moe_block`, `num_experts`, `top_k_experts`,
   `moe_intermediate_size`. Optional integer keys (`num_global_key_value_heads`,
   `num_kv_shared_layers`, `hidden_size_per_layer_input`, `vocab_size_per_layer_input`) reject
   non-null malformed types fail-closed (`Error::Format`, **R18**).
   - `layer_types`: default 5:1 `sliding_attention` / `full_attention` (`(i + 1) % 6 == 0` is full);
     only `"sliding_attention"` and `"full_attention"` are accepted, and the last layer is forced to
     `full_attention` when given as sliding.
   - Per-layer geometry: `full_attention` layers use `global_head_dim` and (when `attention_k_eq_v`)
     `num_global_key_value_heads` (default `num_key_value_heads`; when `attention_k_eq_v = false`
     and `num_global_key_value_heads = null`, as on `E4B`/`E2B`, all donor layers use
     `num_key_value_heads` and `has_v_proj = true`); `sliding_attention` layers use `head_dim` and
     `num_key_value_heads`. On donor layers $i < \mathrm{first\_kv\_shared}$,
     `has_v_proj = !(attention_k_eq_v && !is_swa)`; on shared layers $i \ge \mathrm{first\_kv\_shared}$,
     `has_k_proj = false` and `has_v_proj = false`. When `use_double_wide_mlp = true` (requiring
     `num_kv_shared_layers > 0 && !enable_moe_block`, **R7**), shared layers
     $i \ge \mathrm{first\_kv\_shared}$ double dense FFN intermediate width to
     `2 · intermediate_size` via `checked_mul(2)` (**R7** on overflow).
   - RoPE: `rope_parameters.sliding_attention` defaults to `rope_type = "default"`,
     `rope_theta = 10000.0`; `rope_parameters.full_attention` defaults to `rope_type =
     "proportional"`, `rope_theta = 1000000.0`, `partial_rotary_factor = 0.25`, `factor = 1.0`.
     Proportional RoPE computes `half = global_head_dim / 2`,
     `rope_angles = floor(partial_rotary_factor · global_head_dim / 2)` and stores
     `rope_freqs_global = [factor; rope_angles] ++ [+inf; half − rope_angles]` (unless
     `rope_angles == half && factor == 1.0`, i.e. plain RoPE) so the unrotated tail's inverse
     frequencies are zeroed (§2.3 step 4).
4. **Tensor names, PLE weights, and allowed skips.** Decoder prefix $p$ is taken from the shortest
   `<p>embed_tokens.weight` name (`model.language_model.` on `Gemma4ForConditionalGeneration`).
   Per layer $i$: `{p}layers.{i}.self_attn.q_proj.weight`, `{p}layers.{i}.self_attn.o_proj.weight`,
   `q_norm.weight` (`[head_dim_i]`), and — on donor layers $i < \mathrm{first\_kv\_shared}$ only —
   `k_proj.weight`, `k_norm.weight` (`[head_dim_i]`), and `v_proj.weight` iff `has_v_proj`;
   `input_layernorm.weight`, `post_attention_layernorm.weight`, `pre_feedforward_layernorm.weight`,
   `mlp.{gate,up,down}_proj.weight` (`intermediate_size` on $i < \mathrm{first\_kv\_shared}$, or
   `2 · intermediate_size` on $i \ge \mathrm{first\_kv\_shared}$ when `use_double_wide_mlp`),
   `post_feedforward_layernorm.weight`, optional `layer_scalar` (`[1]` F32;
   `layer_output_scale.weight` alias). When `hidden_size_per_layer_input` ($d_{\mathrm{ple}}$) $> 0$,
   the checkpoint also carries host-only `{p}embed_tokens_per_layer.weight`
   (`[V_ple, L · d_ple]` in `{BF16, F16, F32}`), `{p}per_layer_model_projection.weight`
   (`[L · d_ple, D]`), `{p}per_layer_projection_norm.weight` (`[d_ple]`), and per
   layer `{p}layers.{i}.per_layer_input_gate.weight` (`[d_ple, D]`),
   `{p}layers.{i}.per_layer_projection.weight` (`[D, d_ple]`), and
   `{p}layers.{i}.post_per_layer_input_norm.weight` (`[D]`). With
   `enable_moe_block = true`, every layer also has the parallel MoE branch: `router.proj.weight`
   (`[E, D]` F32 linear), `router.scale` (`[D]` F32), `router.per_expert_scale` (`[E]` F32,
   gathered per expert as the down-expert scale), `experts.gate_up_proj` (`[E, 2·F_exp, D]`) fused
   with `experts.down_proj` (`[E, D, F_exp]`) loaded by `Experts::load_hf_fused_v5`, and
   `pre_feedforward_layernorm_2.weight`, `post_feedforward_layernorm_1.weight`,
   `post_feedforward_layernorm_2.weight`. Final `{p}norm.weight` and an untied `lm_head.weight` (at
   the root or alongside the decoder prefix when `tie_word_embeddings` is not `true`). Block norms
   and safetensors 1-D PLE norm weights (`per_layer_projection_norm.weight`,
   `post_per_layer_input_norm.weight`) keep their stored dtype (preserving `owned_w == 0` mapped
   views, widened in `F32` inside `norm.metal` with `HeadKind::RmsNorm` collapse; GGUF 1-D PLE norms
   decode to `F32`); `F32` scaling/router arrays are widened to materialized `F32` when not already
   `F32` (already-`F32` mapped views are preserved). Multimodal towers (`audio_tower.*`, `embed_audio.*`,
   `vision_tower.*`, `embed_vision.*`, `multi_modal_projector.*`) and redundant
   `layers.{i}.self_attn.{k_proj,v_proj,k_norm,v_norm}.*` on $i \ge \mathrm{first\_kv\_shared}$ are
   the only silently skipped safetensors prefixes.
5. **Zero-copy projections and fused experts.**
   - `Projections::new` returns `Projections::Separate(parts)` unchanged when every part is
     `Linear::Dense` and at least one weight is a mapped view (never fusing mapped weights into an
     owned copy); all-owned dense parts still fuse (`Projections::Fused`). `Separate` and `Fused`
     forward are 0-ULP identical.
   - Mapped fused `experts.gate_up_proj` is split into strided zero-copy views `GateExps`
     (`[E, F_exp, D]`, strides `[2·F_exp·D, D, 1]`, offset `o`) and `UpExps` (offset
     `o + F_exp·D`) via `try_slice(1, ...)`; a non-mapped (owned) weight falls back to contiguous
     copies (`crate::eval`ed). Both paths produce 0-ULP identical `GatherMatmul` forward, VJP `dx`
     and `dw` outputs on `Device::Gpu == Device::Cpu`. The GGUF fused split
     (`crate::gguf::gemma4::load_split_gate_up`) likewise keeps strided views when mapped and only
     materialises `has_quant` copies for non-mapped weights.
6. **Fail-closed refusals (`Error::Unsupported` / `Error::Format`):** invalid KV-sharing topology
   (`num_kv_shared_layers >= num_hidden_layers` **R1**, missing same-kind donor **R2**, shared/donor
   `num_key_value_heads` mismatch **R3**), invalid PLE dimensions (`vocab_size_per_layer_input == 0`
   or `num_layers * d_ple` overflow **R4**), PLE tensor present when `d_ple == 0` (**R5**) or
   missing when `d_ple > 0` (**R6**), `use_double_wide_mlp = true` without KV-sharing or with MoE or
   `intermediate_size * 2` overflow (**R7**), PLE table dtype outside `{BF16, F16, F32}` (**R9**),
   malformed non-null optional integer in `config.json` (**R18**), `attention_bias = true`,
   `use_bidirectional_attention = "all"`, a non-`gelu_pytorch_tanh` `hidden_activation`/`hidden_act`,
   an unsupported `layer_types` entry or `rope_type`, a quantised `.scales` tensor, a donor `v_proj`
   mismatch against `attention_k_eq_v`/layer type, router/experts presence mismatch against
   `enable_moe_block`, a missing `lm_head.weight` when `tie_word_embeddings = false`, and a missing
   `embed_tokens.weight` all fail closed before GPU allocation.
7. **Density for merge.** A BF16 safetensors Gemma 4 model reports `is_dense_float() == true`,
   `weight_kind_summary() == "bf16 dense"` and `activation_dtype() == BF16`; it passes
   `merge_into` / `merge_attached` and safetensors export preconditions (see
   [FP_CONTRACT_LORA_MERGE.md](FP_CONTRACT_LORA_MERGE.md) §3 for the BF16 merge tolerance).

---

## 3. Dense vs Parallel Dense + 128E MoE GeGLU Feed-Forward & Layer Scalar

### 3.1 Dense Block (`blk.{i}.ffn_gate_inp.weight` absent, e.g. `gemma-4-31B-it`)

$$h_f = \mathrm{rms\_norm}(u, w_{\mathrm{ffn\_norm}, i}, \varepsilon)$$
$$y_f = \mathcal{L}_{\mathrm{Down}, i}\!\Bigl(\mathrm{geglu}\bigl(\mathcal{L}_{\mathrm{Gate}, i}(h_f),\, \mathcal{L}_{\mathrm{Up}, i}(h_f)\bigr)\Bigr)$$
$$y_{\mathrm{comb}} = \mathrm{rms\_norm}(y_f, w_{\mathrm{post\_ffw\_norm}, i}, \varepsilon)$$

### 3.2 Parallel Dense + Sparse MoE Block (`blk.{i}.ffn_gate_inp.weight` present, e.g. `gemma-4-26B-A4B-it`)

1. **Shared dense GeGLU branch**:
   $$h_1 = \mathrm{rms\_norm}(u, w_{\mathrm{ffn\_norm}, i}, \varepsilon)$$
   $$y_1 = \mathrm{rms\_norm}\!\left(\mathcal{L}_{\mathrm{Down}, i}\!\Bigl(\mathrm{geglu}\bigl(\mathcal{L}_{\mathrm{Gate}, i}(h_1),\, \mathcal{L}_{\mathrm{Up}, i}(h_1)\bigr)\Bigr),\, w_{\mathrm{post\_ffw\_norm\_1}, i},\, \varepsilon\right)$$
2. **Router over post-attention residual $u$** (computed in `f32`):
   $$r_{\mathrm{in}} = \Bigl(\mathrm{rms\_norm}\bigl(\text{f32}(u),\, \mathbf{1}_D,\, \varepsilon\bigr) \cdot \tfrac{1}{\sqrt{\text{f32}(D)}}\Bigr) \odot s_{\mathrm{gate\_inp}, i}$$
   $$\ell = \mathcal{L}_{\mathrm{router}, i}(r_{\mathrm{in}}) \in \text{F32}^{[B \cdot T, E]}$$
   `(idx, w_route) = moe::route(ell, K, norm = true, dt)` (softmax over $E$, top-$K$ ascending
   expert IDs, renormalised by fixed-tree sum).
3. **128-expert GeGLU branch with per-expert down scale**:
   - $h_2 = \mathrm{rms\_norm}(u, w_{\mathrm{pre\_ffw\_norm\_2}, i}, \varepsilon)$, broadcast across
     the $K$ selected slots to $[B \cdot T, K, D]$.
   - Fused `blk.{i}.ffn_gate_up_exps.weight` (`[E, 2 \cdot F_{\mathrm{exp}}, D]`) is split along
     axis 1 at load time into whole-row `GateExps` (`0..F_exp`) and `UpExps` (`F_exp..2*F_exp`), an
     exact byte move preserving each output row's FMA chain.
   - $a_{\mathrm{exp}} = \mathrm{geglu}\bigl(\mathrm{GateExps}_i(h_2, \mathrm{idx}),\, \mathrm{UpExps}_i(h_2, \mathrm{idx})\bigr)$
   - $d_{\mathrm{exp}} = \mathrm{DownExps}_i(a_{\mathrm{exp}}, \mathrm{idx}) \in \mathrm{dt}^{[B \cdot T, K, D]}$
   - If `blk.{i}.ffn_down_exps.scale` (`F32 [E]`) is present, gather $s_e = s_{\mathrm{down}, i}[\mathrm{idx}]$
     (`[B*T, K, 1]`) and scale $d_{\mathrm{exp}} \leftarrow R_{\mathrm{dt}}(\text{f32}(d_{\mathrm{exp}}) \cdot s_e)$.
   - Combine in ascending expert-ID order via `moe::combine(w_route, d_exp)` and normalise:
     $$y_2 = \mathrm{rms\_norm}\bigl(\mathrm{combine}(w_{\mathrm{route}}, d_{\mathrm{exp}}),\, w_{\mathrm{post\_ffw\_norm\_2}, i},\, \varepsilon\bigr)$$
4. **Branch sum & outer post-FFN norm**:
   $$y_{\mathrm{comb}} = \mathrm{rms\_norm}\bigl(R_{\mathrm{dt}}(y_1 + y_2),\, w_{\mathrm{post\_ffw\_norm}, i},\, \varepsilon\bigr)$$

### 3.3 Residual & Per-Layer Scalar (`layer_output_scale`)

$$z = R_{\mathrm{dt}}(u + y_{\mathrm{comb}})$$
When $d_{\mathrm{ple}} = 0$, $z' = z$; when $d_{\mathrm{ple}} > 0$, Stage B gated PLE injection
(§3.5.2) maps $z \mapsto z'$ before `layer_output_scale`:
$$x^{(i+1)} = \begin{cases}
  R_{\mathrm{dt}}\!\bigl(\text{f32}(z') \cdot \alpha_{\mathrm{layer}, i}\bigr) & \text{if } \texttt{blk.\{i\}.layer\_output\_scale.weight} \text{ present} \\
  z' & \text{otherwise}
\end{cases}$$

### 3.4 Output Head & `tanh` Softcap ($C = 30.0$)

1. $h_{\mathrm{out}} = \mathrm{rms\_norm}(x^{(L)}, w_{\mathrm{output\_norm}}, \varepsilon)$.
2. $z_0 = \mathcal{L}_{\mathrm{head}}(h_{\mathrm{out}})$ (`output.weight`, or tied `token_embd.weight`).
3. Apply `final_logit_softcapping` ($C = 30.0$) in `f32` via `softcap_f32` (`HeadPost`), shared by
   `logits_from_hidden` and `lora::train::target_nlls`.

### 3.5 Per-Layer Embeddings (PLE Stage A & Stage B), Shared-KV Reuse, and Quant Floor

When $d_{\mathrm{ple}} = \text{hidden\_size\_per\_layer\_input}$
(`gemma4.embedding_length_per_layer_input`) $> 0$ (e.g. $d_{\mathrm{ple}} = 256$,
$V_{\mathrm{ple}} = 262144$ on `gemma-4-E4B-it` and `gemma-4-E2B-it`):

#### 3.5.1 Stage A — Precomputation Once Before Layer `0`

1. **Raw token IDs and OOB / media zero-fill**: Stage A inspects raw `tokens_in` *before*
   `model_tokens()` media clamping. For any token with `(id as i32) < 0`, `(id as usize) >= V_ple`,
   or `vision::media::is_media(id)`, $t_{b, s, i} = +0.0_{\mathrm{dt}}^{d_{\mathrm{ple}}}$ with
   **zero table gather** (and zero `madvise` / slice indexing).
2. **Pinned `f64 → f32` scale constants** (`reference::ops::sqrt_f64`, never `1.0_f32 / sqrt_f32(D)`
   which suffers a 1-ULP error `0x3cd105eb` at $D = 1536$):
   - $s_p = \text{f32}\!\bigl(\sqrt{\text{f64}(d_{\mathrm{ple}})}\bigr)$ (`0x41800000` at
     $d_{\mathrm{ple}} = 256$).
   - $s_{\mathrm{ctx}} = \text{f32}\!\bigl(1.0_{\text{f64}} / \sqrt{\text{f64}(D)}\bigr)$
     (`0x3cd105ec` at `E2B` $D = 1536$; `0x3ca1e89b` at `E4B` $D = 2560$).
   - $s_{\mathrm{comb}} = \text{f32}\!\bigl(1.0_{\text{f64}} / \sqrt{2.0_{\text{f64}}}\bigr)$
     (`0x3f3504f3`).
3. **Stage A evaluation order** (reshaping $\mathcal{L}_{\mathrm{model\_proj}}(x^{(0)})$ from
   $[B, T, L \cdot d_{\mathrm{ple}}]$ to $[B, T, L, d_{\mathrm{ple}}]$ *before* $s_{\mathrm{ctx}}$
   scaling so T2 `fuse.rs` collapses steps (b)–(d) into **1 0-ULP `HeadKind::RmsNorm` dispatch**):
   - (a) Host table gather + `reference` decode + scale:
     $$t_i = R_{\mathrm{dt}}\!\bigl(\text{f32}(E_{\mathrm{ple}}[\mathrm{id}, i, :]) \cdot s_p\bigr) \in \mathrm{dt}^{[B, T, d_{\mathrm{ple}}]}$$
   - (b) Context projection & scale:
     $$p = R_{\mathrm{dt}}\!\bigl(\text{f32}(\mathrm{reshape}(\mathcal{L}_{\mathrm{model\_proj}}(x^{(0)}), [B, T, L, d_{\mathrm{ple}}])) \cdot s_{\mathrm{ctx}}\bigr)$$
   - (c) Widened F32 RMSNorm (`w_proj_norm_f32` $\in \text{F32}^{[d_{\mathrm{ple}}]}$):
     $$c = R_{\mathrm{dt}}\!\bigl(\mathrm{rms\_norm\_row}(\text{f32}(p),\, w_{\mathrm{proj\_norm}, \text{f32}},\, \varepsilon)\bigr)$$
   - (d) Combine:
     $$\mathrm{ple} = R_{\mathrm{dt}}\!\bigl((\text{f32}(c) + \text{f32}(t)) \cdot s_{\mathrm{comb}}\bigr) \in \mathrm{dt}^{[B, T, L, d_{\mathrm{ple}}]}$$
     Per-layer slice $\mathrm{ple}_i$ (`[B, T, d_ple]`) is extracted via `try_slice(2, i, i + 1)` +
     `try_reshape(&[B, T, d_ple])`.

#### 3.5.2 Stage B — End-of-Layer Gated Injection (Three-Rounding Tail)

Given post-FFN residual $z = R_{\mathrm{dt}}(u + y_{\mathrm{comb}})$:

1. $\mathrm{gated}_i = \mathrm{geglu}\!\bigl(\mathcal{L}_{\mathrm{inp\_gate}, i}(z),\, \mathrm{ple}_i\bigr) = R_{\mathrm{dt}}\!\bigl(\mathrm{gelu\_tanh\_f32}(\text{f32}(\mathcal{L}_{\mathrm{inp\_gate}, i}(z))) \cdot \text{f32}(\mathrm{ple}_i)\bigr)$.
2. $\mathrm{proj}_i = \mathcal{L}_{\mathrm{proj}, i}(\mathrm{gated}_i) \in \mathrm{dt}^{[B, T, D]}$.
3. **Locked three-rounding tail** (widened `w_post_norm_f32` $\in \text{F32}^{[D]}$, collapsed by T2
   `fuse.rs` into **1 0-ULP `HeadKind::RmsNorm` dispatch** preserving every intermediate `dt`
   rounding):
   $$\mathrm{normed}_i = R_{\mathrm{dt}}\!\bigl(\mathrm{rms\_norm\_row}(\text{f32}(\mathrm{proj}_i),\, w_{\mathrm{post\_norm}, i, \text{f32}},\, \varepsilon)\bigr)$$
   $$z' = R_{\mathrm{dt}}\!\bigl(\text{f32}(z) + \text{f32}(\mathrm{normed}_i)\bigr)$$
   $$x^{(i+1)} = R_{\mathrm{dt}}\!\bigl(\text{f32}(z') \cdot \alpha_{\mathrm{layer}, i}\bigr) \quad (\text{or } z' \text{ if } \alpha_{\mathrm{layer}, i} \text{ absent})$$

#### 3.5.3 Shared-KV Read-Only Reuse & Upstream GGUF Mapping

- Shared layers $i \ge \mathrm{first\_kv\_shared}$ attend over post-`k_norm`, post-`v_norm`,
  post-RoPE $(K_{r_i}, V_{r_i})$ appended by donor layer $r_i$ in the **current** forward pass
  (`new_kv[r_i]` via `KvCache::attend_readonly`, never stale `ca.layers[r_i]`), with zero cache
  append, zero donor cursor advance, and zero RoPE re-application (0-ULP identical to a
  byte-identical copy).
- Upstream Gemma 3n / Gemma 4 GGUF tensor stems: `per_layer_token_embd.weight`,
  `per_layer_model_proj.weight`, `per_layer_proj_norm.weight`, and per-layer
  `blk.{i}.{inp_gate,proj,post_norm,layer_output_scale}.weight`; `gemma4.feed_forward_length`
  parses either a scalar `u32` (`E4B`) or a length-$L$ integer array (`E2B` double-wide shared
  layers, **R8**).
- **GGUF PLE quant floor (**R9**):** all PLE tensors (`per_layer_{token_embd,model_proj,proj_norm}.weight`
  and `blk.{i}.{inp_gate,proj,post_norm}.weight`) accept only `{F32, F16, BF16, Q8_0, Q6_K, Q5_K,
  Q4_K}` and refuse sub-`Q4_K` types (`Q2_K`, `Q3_K`, `IQ*`, etc.). For custom quantisation with
  `gguf_quantize`, `>= Q5_K` (`BF16`/`F16`/`Q8_0` preferred) on `per_layer_token_embd.weight` via
  `--tensor-type` is recommended.

#### 3.5.4 Exact Text Probes

`attention_weights_at`, `attention_o_inputs_at`, and `mlp_activations_at` run Exact
matmul and attention. The probes build Stage A from the scaled text embeddings and
the token rows gathered through `PleTable`. Shared layers project and rotate Q
and read the donor's post-RoPE K and normalized V from the topology's `kv_slot`.
At each layer flush the probe evaluates newly retained donor K/V alongside the
residual and captured outputs. Stage B injects the normalized PLE contribution
after the FFN residual addition and before `layer_output_scale`.
Prompts with image spans return `Error::Unsupported`.
[Probe implementation](../crates/rustymetal/src/gemma4/probes.rs)

---

## 4. Gemma 4 SPM-Style Raw-UTF-8 BPE Tokenizer (`tokenizer.ggml.model = "gemma4"`)

1. **Special / control splitting**: tokens with GGUF `token_type` `3` (control) or `4`
   (user-defined) are matched greedily (leftmost-longest) before normalisation.
2. **Whitespace escaping & newline splitting**: on normal text spans, every ASCII space `' '`
   (`0x20`) is replaced by `"▁"` (`U+2581`, no leading prefix added), and spans are split into
   alternating runs of non-`\n` and `\n` characters (`[^\n]+|[\n]+`).
3. **Newline shortcut & BPE merges**: if a chunk consists solely of `'\n'` and exists in
   `token_to_id`, its token ID is emitted directly; otherwise the chunk is split into UTF-8
   codepoints, merged by `(rank, left_pos)` over `tokenizer.ggml.merges`, and mapped through
   `token_to_id`, falling back per byte to `<0xXX>` uppercase hex tokens when a symbol is absent.
4. **Decoding**: `<0xXX>` byte tokens emit raw byte `0xXX`, and normal tokens replace `"▁"` with
   `' '`. `token_piece_bytes` and `decode_bytes` preserve partial UTF-8 sequences. `decode`
   replaces invalid UTF-8 with `U+FFFD` after assembling the sequence.

The GGUF loader requires `tokenizer.ggml.merges` to be an array of strings. It rejects duplicate
entries, entries without an ASCII space separator, and entries with an empty left piece.

**Hugging Face `tokenizer.json` (`Tokenizer::from_file`, `tokenizer/load.rs` + `tokenizer/spm_bpe.rs`)**
— the same model loaded from the HF file rather than the GGUF metadata:

- **Accepted config**: normalizer is a top-level `Replace(" ", "▁")` (exactly three fields: `type`, `pattern`, `content`), not `Sequence([Replace(...)])`; pre-tokenizer `null` or
  `Split { pattern: " ", behavior: "MergedWithPrevious", invert: false }`; decoder
  `Sequence([Replace("▁", " "), ByteFallback, Fuse])`; model `BPE` with `byte_fallback: true`, no
  dropout, no `ignore_merges`, and no `continuing_subword_prefix` / `end_of_word_suffix`. Anything
  else is refused fail-closed (`normalizer …`, `pre_tokenizer …`, `decoder …`,
  `HF Gemma 4 model must be byte-fallback BPE without dropout, ignore_merges or affixes`).
- **Added tokens** are matched verbatim before the model (`verbatim_ids`), so a text span matching
  a control token is never merged into neighbours; an added token with `normalized: true` is
  refused (`HF Gemma 4 added token {content:?} uses normalized: true`).
- **Merges** are ranked by their index in `model.merges` (packed `(left_id, right_id) ->
  (rank, merged_id)` fast table when every merged token is in the vocab, else a `"left right"`
  string fallback for synthetic merges); `▁` whitespace escaping and `<0xXX>` byte fallback are the
  same rules as items 2–4 above. Missing `<0xXX>` for a byte that must be produced is refused
  fail-closed.
- Tests: `crates/rustymetal/tests/hf_convert/hf_gemma4_tokenizer.rs` (synthetic `tokenizer.json` round-trips,
  fail-closed config validation, `dpo::chat` SFT/preference encoding).

---

## 5. Native LoRA / QLoRA & Test Obligations

- Every block's 2-D projections (`self_attn.{q,o}_proj`, `self_attn.k_proj` on donor layers
  $i < \mathrm{first\_kv\_shared}$ [`has_k_proj`], `self_attn.v_proj` on donor layers with
  `attn_v.weight` [`has_v_proj`], and dense `mlp.{gate,up,down}_proj` honoring per-layer
  `intermediate_size`) are adaptable via `LoraAdapter` / `LoraTrainer` with PEFT path prefix
  `base_model.model.model.language_model.` (matching Hugging Face PEFT on
  `Gemma4ForConditionalGeneration`). PLE projections (`per_layer_model_projection`,
  `per_layer_input_gate`, `per_layer_projection`) do not take LoRA adapters (**R14**), and
  `merge_into(..., Some(target_dtype))` is refused on PLE models (**R14**; same-dtype
  `merge_into(..., None)` is supported on dense float PLE models). Slice 1 refuses `B > 1` batched
  decode (**R10**) and `serve --slots > 1` (**R11**) on PLE / shared-KV models.
  Exact text probes and eligible non-directional WSP edits support these checkpoints.
  With a positive checkpoint interval and a model-owned adapter active, the traced
  forward refuses activation checkpointing if `hidden_size_per_layer_input > 0` or
  `num_kv_shared_layers > 0`. PLE alone triggers the refusal. Use `--checkpoint-every 0`
  for uncheckpointed training.
  [Activation checkpointing contract](FP_CONTRACT_GRAD_CHECKPOINT.md#1-activation-checkpointing)
  Gemma 4 PLE residual-direction projection and MGS bases require a Stage B Jacobian pullback
  and are refused by the [WSP contract](FP_CONTRACT_WSP.md#8-weighteditsession-editops--t0-locators).
- `--targets` that name MoE experts or a shared expert (`experts`, `attn+experts`, `shared-expert`,
  ...) are refused: the 128 routed experts take no adapters, and Gemma 4 has no `shared_expert`
  (its always-on branch is the dense `mlp.*` above, adapted by `mlp` / `attn+mlp` / `all-linear`).
  `merge_into` / safetensors export, norm `modules_to_save`, and `FullTrainer` are refused
  on Gemma 4 **GGUF** (block-quantised) models; deploy an adapter with `--adapter` or `serve --lora`.
  `imatrix` runs on dense and MoE `gemma4` GGUF (`imatrix::collect::gemma4`) and refuses PLE / shared-KV
  variants (**R15**, `Error::Unsupported`).
  Dense floating-point Gemma 4 checkpoints — including the multi-shard BF16 Hugging Face safetensors
  loader (§2.4) — satisfy `is_dense_float()`, are reported as `weight_kind_summary() == "bf16 dense"`
  (or `"f32 dense"`), and **are** accepted by `merge_into` / `merge_attached` and safetensors export
  (subject to the BF16 tolerance in [FP_CONTRACT_LORA_MERGE.md](FP_CONTRACT_LORA_MERGE.md) §3).
- `crates/rustymetal/tests/gemma4/main.rs` enforces 0-ULP `Device::Gpu == Device::Cpu == reference` forward
  parity on both dense and parallel Dense+MoE `gemma4` GGUFs (including $d_i = 512$ global `k_eq_v`
  layers and $d_i = 256$ SWA layers past the window boundary), 0-ULP cache/chunk/decode invariance,
  0-ULP `Device::Gpu == Device::Cpu` QLoRA training + PEFT save/reload parity, `"gemma4"` BPE
  tokenizer + `<0xXX>` fallback round-trips, non-equivalent mutation checks, and fail-closed
  refusals (`fused_qkv` / `nvfp4down` `Error::Unsupported`; malformed `shared_kv_layers` /
  `embedding_length_per_layer_input` topology `Error::Format` per §2.1 **R1**–**R3**; KV
  window/quant overrides `Error::Unsupported`).
- **Zero-copy BF16 Gemma 4 safetensors invariants (tests):**
  1. *8 GiB window cap:* `crates/rustymetal/src/filemap/tests.rs` `tests::view_at_keeps_bfloat16_elements_in_u32_past_8_gib`
     asserts an offset past 8 GiB with `esize = 2` (BF16) still resolves `view_at` via `u32` element
     indexing.
  2. *Mapped `Separate` projections:* `tests/gemma4/safetensors.rs`
     `mapped_qkv_and_gate_up_projections_stay_separate_owned_fuse` asserts mapped dense q/k/v and
     gate/up stay `Projections::Separate` (`owned` copies still fuse), and `Separate` forward is
     0-ULP bit-identical to `Fused` on both devices.
  3. *Strided fused experts:* `tests/gemma4/safetensors.rs`
     `mapped_fused_bf16_experts_keep_strided_views_and_match_contiguous_gather_matmul` asserts
     mapped `[E, 2·I, D]` gate/up remain zero-copy strided views (`strides = [2·I·D, D, 1]`,
     `up.offset = gate.offset + I·D`) whose `GatherMatmul` forward + VJP `dx`/`dw` match a contiguous
     copy 0-ULP; `non_mapped_fused_bf16_experts_fall_back_to_contiguous_copies` asserts the
     non-mapped fallback copies with row-major strides and identical bits.
  4. *`--low-mem` multi-shard residency:* `crates/rustymetal/tests/alloc_counters/gemma4_zero_copy_memory.rs`
     `low_mem_multi_shard_bf16_gemma4_loads_with_zero_owned_weight_bytes` (own test binary, 256 MiB
     `alloc::set_max_cached_bytes` pool) loads a synthetic 2-shard BF16 checkpoint (dense + 4E MoE)
     with `weight_bytes_split() == (0, mapped)` (owned `== 0` for every BF16 weight), `alloc::owned_bytes()`
     unchanged (zero shard heap copies), mapped bytes covering all BF16 weights including
     gate/up/down experts, and all counters restored on drop.
  5. *BF16 LoRA merge tolerance:* `tests/gemma4/safetensors.rs`
     `bf16_gemma4_lora_merge_round_trip_matches_documented_tolerance` asserts the merged-vs-unmerged
     row-normalised logits gap is within `BF16_MERGE_ROW_GAP_TOL = 1.0e-1` (measured `~5.06e-2`;
     **not** 0-ULP), a bit-exact single-rounding oracle on merged weights,
     `merge_attached` == `merge_into` logits bits, `B = 0` adapter identity, frozen base weights,
     and `Device::Gpu == Device::Cpu` merged logits bits. Loader refusal messages are covered by
     `gemma4_hf_loader_refuses_unsupported_configs_and_tensors`; the unmapped-file warning by
     `crates/rustymetal/src/safetensors.rs` `tests::not_mapped_warning_names_the_file_and_says_copied`.
