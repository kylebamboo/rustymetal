# Floating-Point Contract: Gemma 4 (`gemma4`)

This companion contract specifies the exact floating-point, schedule, and tokenizer semantics of
**Gemma 4** (`general.architecture = "gemma4"`, including dense checkpoints such as
`gemma-4-31B-it` and parallel Dense + 128-expert MoE checkpoints such as `gemma-4-26B-A4B-it`, plus
community fine-tunes sharing the `gemma4` GGUF architecture, and Hugging Face `model_type =
"gemma4"` / `"gemma4_text"` multi-shard dense BF16 safetensors checkpoints — §2.4) for inference and
LoRA / QLoRA fine-tuning. All arithmetic inherits Tier-2 (`Device::Gpu == Device::Cpu`, 0-ULP) from
[FP_CONTRACT.md](FP_CONTRACT.md) and the owned `tanh_f32` / `softcap_f32` transcendentals from
[FP_CONTRACT_INKLING2.md](FP_CONTRACT_INKLING2.md); no Metal math-library transcendentals are used.
Gemma 4 has no shader file of its own, but it added code to shared ones: the T2 MoE decode node
`Prim::GatherGgufGeglu` runs `rx_geglu_f32` (§1) inside the fused gate + up kernels of
`gguf_moe.metal`, and the T1 (`ExecMode::Fast`) GGUF MoE tiles in `fast/gguf_mm_t1.metal` have a GeGLU
epilogue. Under `ExecMode::Fast`, `fast/flash_attn_t1.metal` and `fast/flash_attn_wide_t1.metal` (prefill) and the split-K decode kernels
also run the `d = 512` global layers (§2.3). Gemma 4 decode in the Fast tier also takes fused T1 kernels that are not
0-ULP against the CPU definition below (Exact tier keeps every one of them off): `t1_moe_gguf_q40_{qmv,act}` for Q4_0
MoE experts (`msl/fast/moe_q40_t1.metal`; one lane per 32-element block, `d * sum((q - 8) * x)` order),
`Prim::FastMoeCombineRmsNorm` (folds `down_exps_scale`, `combine` and `post_ffw_norm_2`; `e >= E` yields a canonical
quiet NaN) and `Prim::FastGemma4PostAttnNorms` (computes `u`, `h_mlp`, `h2` and the `f32` router input in one dispatch);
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

---

## 2. Heterogeneous 5:1 SWA / Global Attention & Proportional RoPE

Let $D$ be `embedding_length`, $L$ be `block_count`, $H$ be `attention.head_count`, $W$ be
`attention.sliding_window` (`1024`), and $\varepsilon = \text{f32}(\text{layer\_norm\_rms\_epsilon})$
(`1e-6`).

### 2.1 Fail-Closed Variant Scope

- `attention.shared_kv_layers` must be `0` (or absent) and `embedding_length_per_layer_input` must
  be `0` (or absent); checkpoints setting either $> 0$ (e.g. `E2B`/`E4B` KV-sharing PLE mobile
  variants) or fused `blk.{i}.attn_qkv.weight` are refused fail-closed with `Error::Unsupported`
  naming the feature.
- Per-layer $\mathrm{is\_swa}[i]$ ($i \in [0, L)$) is read from
  `attention.sliding_window_pattern` (`[true, true, true, true, true, false, ...]` 5:1 cycle).
- Per-layer head dimension and KV head count:
  - $d_i = \text{attention.key\_length\_swa}$ (`256`) if $\mathrm{is\_swa}[i]$ else
    $\text{attention.key\_length}$ (`512`), requiring `value_length[_swa] == key_length[_swa]`.
  - $H_{kv, i} = \text{attention.head\_count\_kv}[i]$ (scalar or length-$L$ integer array; e.g.
    `8` on SWA layers and `2` on global layers for `26B-A4B`, `16` / `4` for `31B`).

### 2.2 Embedding Scale

Token embeddings are multiplied by $\sqrt{D}$ immediately after lookup:

$$x^{(0)} = R_{\mathrm{dt}}\!\bigl(\text{f32}(\mathrm{embed}(\text{tokens})) \cdot \sqrt{\text{f32}(D)}\bigr)$$

### 2.3 Per-Layer Attention, `k_eq_v`, Parameterless V-Norm, and `scale = 1.0`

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
   - On cached SWA layers ($w_i = W > 0$) over flat KV storage (`ring = 0`), `KvCache::attend_window`
     normatively slices the KV view starting at $w_0 = \max(0, \text{offset} + 1 - W) \mathbin{\&} \neg 255$
     (`Exact`, preserving $(j - w_0) \equiv j \pmod{256}$ 256-lane `rx_tg_sum` tree congruence) or
     $\mathbin{\&} \neg 127$ (`Flash`, preserving 128-key segment alignment) with relative query
     offset $\text{offset} - w_0$ — 0-ULP bit-identical to scanning $[0, \text{need})$ (for finite
     non-overflowing evicted K/V on `Exact`; unconditionally on `Flash`) while bounding SWA decode
     reads to $< W + 256$ keys at any context length.
   - If `AttnImpl::Flash` is opted in, every layer runs flash (`Prim::FlashAttention`), the global
     layers' $d_i = 512$ included (flash covers $D \le 512$: [FP_CONTRACT_FLASH_KV.md](FP_CONTRACT_FLASH_KV.md),
     "Head dims above 256"). This is the T2 path (`--exact` / `--t2`, and every library / training
     entry point); earlier builds ran $d_i > 256$ layers as `AttnImpl::Exact` here.
   - Under `ExecMode::Fast` (the `generate` / `serve` default) with an unquantised, unwindowed cache,
     `KvCache::attend_window_mode` sends every layer with $d_i \in \{256, 512\}$ to the T1 kernels
     instead, whatever `--attn` says: `flash_attn_t1` for prefill calls of at least
     `T1_FLASH_MIN_TQ` rows and the split-K FlashDecoding kernel for decode of up to 4 rows at any key count
     (before December 2026 only from 256 visible keys: at 64 keys the T2 flash decode took 46 us per call
     against 17 us). These are T1 (not 0-ULP against the CPU). A T1 call those kernels do not take (5 to 15 rows:
     above the T1 decode cap and below the T1 prefill minimum) runs T2 flash, at every $d_i \le 512$, which
     is the CPU stream's definition.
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
2. **8 GiB mapped-window cap.** `filemap::window_cap` caps a single mapped window at
   `2 · (2^32 − 1)` bytes page-rounded (~8 GiB). BF16/F16 element indexing uses `esize = 2`, so
   offsets past 8 GiB remain representable in `u32` element units (`view_at(esize = 2)` stays valid;
   `docs/MAPPED_WEIGHTS.md`).
3. **Config keys (`text_config`, falling back to the root).** `hidden_size`, `num_hidden_layers`,
   `num_attention_heads`, `num_key_value_heads` (default `num_attention_heads`), `head_dim` (SWA
   head dim; default `hidden_size / num_attention_heads`), `global_head_dim` (default 512; both must
   be positive, even and `<= 512`), `intermediate_size`, `vocab_size`, `rms_norm_eps` (default
   `1e-6`), `sliding_window` (default 512), `tie_word_embeddings`, `final_logit_softcapping`
   (default `0.0`, i.e. off), `hidden_activation` / `hidden_act` (only `gelu_pytorch_tanh`),
   `layer_types`, `rope_parameters`, `attention_k_eq_v`, `num_global_key_value_heads`,
   `enable_moe_block`, `num_experts`, `top_k_experts`, `moe_intermediate_size`.
   - `layer_types`: default 5:1 `sliding_attention` / `full_attention` (`(i + 1) % 6 == 0` is full);
     only `"sliding_attention"` and `"full_attention"` are accepted, and the last layer is forced to
     `full_attention` when given as sliding.
   - Per-layer geometry: `full_attention` layers use `global_head_dim` and (when `attention_k_eq_v`)
     `num_global_key_value_heads` (default `num_key_value_heads`); `sliding_attention` layers use
     `head_dim` and `num_key_value_heads`. `has_v_proj = !(attention_k_eq_v && !is_swa)` — global
     `k_eq_v` layers have no `v_proj` tensor and reuse $v_0 = k_0$ (§2.3).
   - RoPE: `rope_parameters.sliding_attention` defaults to `rope_type = "default"`,
     `rope_theta = 10000.0`; `rope_parameters.full_attention` defaults to `rope_type =
     "proportional"`, `rope_theta = 1000000.0`, `partial_rotary_factor = 0.25`, `factor = 1.0`.
     Proportional RoPE computes `half = global_head_dim / 2`,
     `rope_angles = floor(partial_rotary_factor · global_head_dim / 2)` and stores
     `rope_freqs_global = [factor; rope_angles] ++ [+inf; half − rope_angles]` (unless
     `rope_angles == half && factor == 1.0`, i.e. plain RoPE) so the unrotated tail's inverse
     frequencies are zeroed (§2.3 step 4).
4. **Tensor names and layout.** Decoder prefix $p$ is taken from the shortest
   `<p>embed_tokens.weight` name (`model.language_model.` on `Gemma4ForConditionalGeneration`).
   Per layer $i$: `{p}layers.{i}.self_attn.{q,k,o}_proj.weight`, `v_proj.weight` iff
   `has_v_proj`, `q_norm.weight`, `k_norm.weight` (`[head_dim_i]`), `input_layernorm.weight`,
   `post_attention_layernorm.weight`, `pre_feedforward_layernorm.weight`,
   `mlp.{gate,up,down}_proj.weight`, `post_feedforward_layernorm.weight`, optional `layer_scalar`
   (`[1]` F32; `layer_output_scale.weight` alias). With `enable_moe_block = true`, every layer also
   has the parallel MoE branch: `router.proj.weight` (`[E, D]` F32 linear), `router.scale` (`[D]`
   F32), `router.per_expert_scale` (`[E]` F32, gathered per expert as the down-expert scale),
   `experts.gate_up_proj` (`[E, 2·F_exp, D]`) fused with `experts.down_proj` (`[E, D, F_exp]`)
   loaded by `Experts::load_hf_fused_v5`, and `pre_feedforward_layernorm_2.weight`,
   `post_feedforward_layernorm_1.weight`, `post_feedforward_layernorm_2.weight`. Final
   `{p}norm.weight` and an untied `lm_head.weight` (at the root or alongside the decoder prefix when
   `tie_word_embeddings` is not `true`). Norms keep their stored dtype; F32 scaling/router arrays
   are widened only when not already `F32` (mapped views preserved).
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
6. **Fail-closed refusals (`Error::Unsupported` / `Error::Format`):** PLE/mobile-variant tensors
   (`per_layer_input`, `embed_tokens_per_layer`, `per_layer_model_projection`, `per_layer_projection`),
   `hidden_size_per_layer_input > 0`, `num_kv_shared_layers > 0`, `use_double_wide_mlp = true`,
   `attention_bias = true`, `use_bidirectional_attention = "all"`, a non-`gelu_pytorch_tanh`
   `hidden_activation`/`hidden_act`, an unsupported `layer_types` entry or `rope_type`, a quantised
   `.scales` tensor, a `v_proj` mismatch against `attention_k_eq_v`/layer type, router/experts
   presence mismatch against `enable_moe_block`, a missing `lm_head.weight` when
   `tie_word_embeddings = false`, and a missing `embed_tokens.weight` all fail with a message naming
   the offending key/tensor (for example `Gemma 4 hidden_size_per_layer_input > 0 (per-layer token
   embedding mobile variant is not supported)` and
   `{name}: quantised tensors are not supported by the Gemma 4 safetensors loader (dense float only)`).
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
$$x^{(i+1)} = \begin{cases}
  R_{\mathrm{dt}}\!\bigl(\text{f32}(z) \cdot \alpha_{\mathrm{layer}, i}\bigr) & \text{if } \texttt{blk.\{i\}.layer\_output\_scale.weight} \text{ present} \\
  z & \text{otherwise}
\end{cases}$$

### 3.4 Output Head & `tanh` Softcap ($C = 30.0$)

1. $h_{\mathrm{out}} = \mathrm{rms\_norm}(x^{(L)}, w_{\mathrm{output\_norm}}, \varepsilon)$.
2. $z_0 = \mathcal{L}_{\mathrm{head}}(h_{\mathrm{out}})$ (`output.weight`, or tied `token_embd.weight`).
3. Apply `final_logit_softcapping` ($C = 30.0$) in `f32` via `softcap_f32` (`HeadPost`), shared by
   `logits_from_hidden` and `lora::train::target_nlls`.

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
4. **Decoding**: `<0xXX>` byte tokens emit raw byte `0xXX`; normal tokens replace `"▁"` with `' '`.

---

## 5. Native LoRA / QLoRA & Test Obligations

- Every block's 2-D projections (`self_attn.{q,k,o}_proj`, `self_attn.v_proj` on layers with
  `attn_v.weight`, and dense `mlp.{gate,up,down}_proj`) are adaptable via `LoraAdapter` /
  `LoraTrainer` with PEFT path prefix `base_model.model.model.language_model.` (matching Hugging
  Face PEFT on `Gemma4ForConditionalGeneration`).
- `--targets` that name MoE experts or a shared expert (`experts`, `attn+experts`, `shared-expert`,
  ...) are refused: the 128 routed experts take no adapters, and Gemma 4 has no `shared_expert`
  (its always-on branch is the dense `mlp.*` above, adapted by `mlp` / `attn+mlp` / `all-linear`).
  `merge_into` / safetensors export, norm `modules_to_save`, `FullTrainer` and `imatrix` are refused
  on Gemma 4 **GGUF** (block-quantised) models; deploy an adapter with `--adapter` or `serve --lora`.
  Dense floating-point Gemma 4 checkpoints — including the multi-shard BF16 Hugging Face safetensors
  loader (§2.4) — satisfy `is_dense_float()`, are reported as `weight_kind_summary() == "bf16 dense"`
  (or `"f32 dense"`), and **are** accepted by `merge_into` / `merge_attached` and safetensors export
  (subject to the BF16 tolerance in [FP_CONTRACT_LORA_MERGE.md](FP_CONTRACT_LORA_MERGE.md) §3).
- `crates/rustymetal/tests/gemma4/main.rs` enforces 0-ULP `Device::Gpu == Device::Cpu == reference` forward
  parity on both dense and parallel Dense+MoE `gemma4` GGUFs (including $d_i = 512$ global `k_eq_v`
  layers and $d_i = 256$ SWA layers past the window boundary), 0-ULP cache/chunk/decode invariance,
  0-ULP `Device::Gpu == Device::Cpu` QLoRA training + PEFT save/reload parity, `"gemma4"` BPE
  tokenizer + `<0xXX>` fallback round-trips, non-equivalent mutation checks, and fail-closed
  refusals (`shared_kv_layers > 0`, `embedding_length_per_layer_input > 0`, KV window/quant
  overrides).
- **Zero-copy BF16 Gemma 4 safetensors invariants (tests):**
  1. *8 GiB window cap:* `crates/rustymetal/src/filemap.rs` `tests::view_at_keeps_bfloat16_elements_in_u32_past_8_gib`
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
  4. *`--low-mem` multi-shard residency:* `crates/rustymetal/tests/gemma4_zero_copy_memory.rs`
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
