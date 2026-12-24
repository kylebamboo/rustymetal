//! Gemma 4 (`general.architecture = "gemma4"`, e.g. `gemma-4-26B-A4B-it` parallel Dense + 128E MoE
//! and `gemma-4-31B-it` dense) decoder forward, owned `gelu_tanh_f32` / `geglu_f32`, heterogeneous
//! 5:1 SWA / global `k_eq_v` unit-scale attention (`head_dim = 256 / 512`), proportional RoPE,
//! and custom pre-router MoE branch (`docs/FP_CONTRACT_GEMMA4.md`).

mod batch_decode;
mod probes;
pub(crate) mod safetensors;
pub(crate) use batch_decode::forward_batch_tokens_selected;
pub(crate) use batch_decode::{
    finish_gemma4_moe_down, post_attn_norms, run_gemma4_moe, run_gemma4_moe_and_post_ffn_norms,
    run_gemma4_moe_mode, run_gemma4_moe_pre_down,
};
pub(crate) use probes::{probe_attention_o_inputs, probe_attention_weights, probe_mlp_activations};

use crate::inkling2::tanh_f32;
use crate::kvcache::{KvCache, KvCacheConfig, KvDims, KvEstimate, KvUse};
use crate::llama4::scaled_tables_with_freqs;
use crate::moe::{Experts, route};
use crate::nn::{Config, FeedForward, Linear, LlamaModel, Mixer, RmsNorm};
use crate::steer;
use crate::{Array, AttnImpl, AttnMask, BinaryOp, Device, Dtype, Error, MatmulImpl, Result};

/// `0.044715_f32` (`ggml` `GELU_COEF_A`, `docs/FP_CONTRACT_GEMMA4.md` §1).
pub const GELU_COEF_A: f32 = 0.044_715;
/// `sqrt(2 / pi)` in `f32` (`0x3f4c422a`, `ggml` `SQRT_2_OVER_PI`, `docs/FP_CONTRACT_GEMMA4.md` §1).
pub const SQRT_2_OVER_PI: f32 = 0.797_884_6;

/// Owned `tanh`-approximated GELU on an `F32` array (`docs/FP_CONTRACT_GEMMA4.md` §1):
/// `(0.5 * x) * (1.0 + tanh_f32((SQRT_2_OVER_PI * x) * (1.0 + GELU_COEF_A * (x * x))))`.
pub fn gelu_tanh_f32(x: &Array) -> Result<Array> {
    let dev = x.device();
    let s = |v: f32| Array::scalar(v, dev);
    let x2 = x.try_binary(x, BinaryOp::Mul)?;
    let poly = s(1.0)?.try_binary(&s(GELU_COEF_A)?.try_binary(&x2, BinaryOp::Mul)?, BinaryOp::Add)?;
    let arg = s(SQRT_2_OVER_PI)?.try_binary(x, BinaryOp::Mul)?.try_binary(&poly, BinaryOp::Mul)?;
    let one_plus_t = s(1.0)?.try_binary(&tanh_f32(&arg)?, BinaryOp::Add)?;
    s(0.5)?.try_binary(x, BinaryOp::Mul)?.try_binary(&one_plus_t, BinaryOp::Mul)
}

/// The defining GeGLU graph `R_dt(gelu_tanh_f32(f32(gate)) * f32(up))` (`docs/FP_CONTRACT_GEMMA4.md` §1).
fn geglu_graph(gate: &Array, up: &Array) -> Result<Array> {
    let dt = gate.dtype();
    let g = gelu_tanh_f32(&gate.try_astype(Dtype::F32)?)?;
    g.try_binary(&up.try_astype(Dtype::F32)?, BinaryOp::Mul)?.try_astype(dt)
}

/// `R_dt(gelu_tanh_f32(f32(gate)) * f32(up))` (`docs/FP_CONTRACT_GEMMA4.md` §1). During reverse-mode
/// tracing this registers an explicit `geglu_vjp` over `[gate, up]` that recomputes the defining
/// graph's backward (0-ULP vs differentiating the defining graph; `docs/FP_CONTRACT_GRAD_CHECKPOINT.md` §3).
pub fn geglu(gate: &Array, up: &Array) -> Result<Array> {
    let out = geglu_graph(gate, up)?;
    if crate::grad::is_tracing() {
        let (g_cap, u_cap) = (gate.clone(), up.clone());
        let (g_in, u_in) = (g_cap.clone(), u_cap.clone());
        crate::grad::register_custom_vjp(&out, vec![g_cap.clone(), u_cap.clone()], move |g, active| {
            let (need_g, need_u) = (active.contains(&g_cap.ptr_id()), active.contains(&u_cap.ptr_id()));
            if !need_g && !need_u {
                return Ok(vec![None, None]);
            }
            let (_, gs) = crate::grad::vjp(
                |p| Ok(vec![geglu_graph(&p[0], &p[1])?]),
                &[g_in.clone(), u_in.clone()],
                std::slice::from_ref(g),
            )?;
            Ok(vec![need_g.then(|| gs[0].clone()), need_u.then(|| gs[1].clone())])
        });
    }
    Ok(out)
}

/// Gemma 4 (`gemma4`) architecture hyper-parameters beyond [`Config`].
#[derive(Clone, Debug, PartialEq)]
pub struct Gemma4Config {
    pub sliding_window: usize, pub is_swa: Vec<bool>, pub head_dim_global: usize, pub head_dim_swa: usize,
    pub num_kv_heads_per_layer: Vec<usize>, pub rope_freq_base_global: f64, pub rope_freq_base_swa: f64,
    pub final_logit_softcapping: f32, pub num_experts: usize, pub num_experts_per_tok: usize,
    pub expert_intermediate_size: usize, pub hidden_size_per_layer_input: usize,
    pub vocab_size_per_layer_input: usize, pub num_kv_shared_layers: usize, pub use_double_wide_mlp: bool,
}

impl Gemma4Config {
    pub fn has_ple_or_kv_sharing(&self) -> bool {
        self.hidden_size_per_layer_input > 0 || self.num_kv_shared_layers > 0
    }
}

/// Validated donor-only KV-sharing and per-layer FFN topology (`docs/FP_CONTRACT_GEMMA4.md` §2.1).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Gemma4Topology {
    pub cache_layers: usize, pub kv_slot: Vec<usize>, pub mlp_intermediate: Vec<usize>,
    pub donor_kv_heads_swa: usize, pub donor_kv_heads_global: usize,
}

/// Validate KV-sharing donor topology, PLE dimension bounds, and double-wide FFN geometry.
pub fn resolve_gemma4_layer_topology(cfg: &Gemma4Config, num_layers: usize, base_inter: usize, ffn_inter: &[usize]) -> Result<Gemma4Topology> {
    if cfg.num_kv_shared_layers >= num_layers {
        return Err(Error::Format(format!("Gemma 4 topology: num_kv_shared_layers ({}) must be < num_hidden_layers ({num_layers})", cfg.num_kv_shared_layers)));
    }
    let first_kv_shared = num_layers - cfg.num_kv_shared_layers;
    if cfg.hidden_size_per_layer_input > 0 && (cfg.vocab_size_per_layer_input == 0 || num_layers.checked_mul(cfg.hidden_size_per_layer_input).is_none()) {
        return Err(Error::Format("Gemma 4 PLE: vocab_size_per_layer_input must be > 0 and num_layers * hidden_size_per_layer_input must not overflow".into()));
    }
    let doubled = if cfg.use_double_wide_mlp {
        if cfg.num_kv_shared_layers == 0 || cfg.num_experts > 0 {
            return Err(Error::Format("Gemma 4 use_double_wide_mlp = true requires num_kv_shared_layers > 0 and dense FFN".into()));
        }
        base_inter.checked_mul(2).ok_or_else(|| Error::Format(format!("Gemma 4 double-wide intermediate_size {base_inter} * 2 overflows")))?
    } else {
        base_inter
    };
    let mut kv_slot = Vec::with_capacity(num_layers);
    let mut swa_donor = None;
    let mut glo_donor = None;
    for i in 0..first_kv_shared {
        let (swa, hkv) = (cfg.is_swa[i], cfg.num_kv_heads_per_layer[i]);
        let (kind, seen) = if swa { ("sliding", &mut swa_donor) } else { ("global", &mut glo_donor) };
        match *seen {
            Some((r, a)) if a != hkv => return Err(Error::Format(format!("Gemma 4 donor layers of kind {kind} disagree on attention head_count_kv (layer {r} has {a}, layer {i} has {hkv})"))),
            None => *seen = Some((i, hkv)),
            Some(_) => {}
        }
        kv_slot.push(i);
    }
    for l in first_kv_shared..num_layers {
        let swa = cfg.is_swa[l];
        let kind = if swa { "sliding" } else { "global" };
        let donor = (0..first_kv_shared).rev().find(|&r| cfg.is_swa[r] == swa).ok_or_else(|| {
            Error::Format(format!("Gemma 4 topology: shared layer {l} ({kind}) has no non-shared donor in 0..{first_kv_shared}"))
        })?;
        let (want, got) = (cfg.num_kv_heads_per_layer[donor], cfg.num_kv_heads_per_layer[l]);
        if got != 0 && got != want {
            return Err(Error::Format(format!("Gemma 4 topology: shared layer {l} num_key_value_heads ({got}) != donor layer {donor} ({want})")));
        }
        kv_slot.push(donor);
    }
    let mlp_intermediate = if !ffn_inter.is_empty() {
        ffn_inter.to_vec()
    } else {
        (0..num_layers).map(|i| if cfg.use_double_wide_mlp && i >= first_kv_shared { doubled } else { base_inter }).collect()
    };
    Ok(Gemma4Topology {
        cache_layers: first_kv_shared, kv_slot, mlp_intermediate,
        donor_kv_heads_swa: swa_donor.map_or(0, |(_, h)| h), donor_kv_heads_global: glo_donor.map_or(0, |(_, h)| h),
    })
}

/// Model-level Per-Layer Embedding (Stage A) weights and pinned `f64 -> f32` scale constants.
#[derive(Clone)]
pub struct Gemma4Ple {
    pub dim: usize, pub table: crate::ple::PleTable, pub model_projection: Linear, pub projection_norm: RmsNorm,
    pub s_p: f32, pub s_ctx: f32, pub s_comb: f32,
}

impl Gemma4Ple {
    /// Pinned `f64 -> f32` scales `(s_p, s_ctx, s_comb)` (`docs/FP_CONTRACT_GEMMA4.md` §3.5.1).
    pub fn scales(d_ple: usize, d_model: usize) -> (f32, f32, f32) {
        (
            reference::ops::sqrt_f64(d_ple as f64) as f32,
            (1.0_f64 / reference::ops::sqrt_f64(d_model as f64)) as f32,
            (1.0_f64 / reference::ops::sqrt_f64(2.0_f64)) as f32,
        )
    }
}

/// Per-layer Per-Layer Embedding (Stage B) gated injection weights.
#[derive(Clone)]
pub struct Gemma4LayerPle {
    pub input_gate: Linear, pub projection: Linear, pub post_norm: RmsNorm,
}

/// Parallel 128-expert GeGLU MoE branch on a Gemma 4 layer (`gemma-4-26B-A4B-it`).
#[derive(Clone)]
pub struct Gemma4MoeBranch {
    /// `blk.{i}.ffn_gate_inp.weight` (`[E, D]`).
    pub router: Linear,
    /// `blk.{i}.ffn_gate_inp.scale` (`F32 [D]`).
    pub router_scale: Array,
    pub gate_exps: Experts,
    pub up_exps: Experts,
    pub down_exps: Experts,
    /// Optional `blk.{i}.ffn_down_exps.scale` (`F32 [E]`).
    pub down_exps_scale: Option<Array>,
    pub down_exps_scale_src_dtype: Dtype,
    /// `blk.{i}.pre_ffw_norm_2.weight` (`[D]`).
    pub pre_ffw_norm_2: RmsNorm,
    /// `blk.{i}.post_ffw_norm_1.weight` (`[D]`, applied to the dense shared MLP branch).
    pub post_ffw_norm_1: RmsNorm,
    /// `blk.{i}.post_ffw_norm_2.weight` (`[D]`, applied to the MoE branch).
    pub post_ffw_norm_2: RmsNorm,
}

impl Gemma4MoeBranch {
    /// Compute top-k expert routing `(idx: U32 [T, top_k], weights: dt [T, top_k])` from the
    /// post-attention residual `u` (NOT `h_mlp = post_attn_norm(u)`; `docs/FP_CONTRACT_WSP.md` §4).
    pub fn route_tokens(&self, u: &Array, eps: f32, top_k: usize) -> Result<(Array, Array)> {
        let d = u.shape().last().copied().unwrap_or(0);
        let rows = u.size().checked_div(d).unwrap_or(0);
        if rows == 0 || d == 0 {
            return Err(Error::InvalidArgument(format!("Gemma4MoeBranch::route_tokens requires non-empty input, got {:?}", u.shape())));
        }
        let dev = u.device();
        let dt = u.dtype();
        let sqrt_d = reference::ops::sqrt(d as f32);
        let unit_d_f32 = Array::scalar(1.0, dev)?.try_broadcast_to(&[d])?;
        let inv_sqrt_d = Array::scalar(reference::ops::div(1.0, sqrt_d), dev)?;
        let u2 = u.try_reshape(&[rows, d])?;
        let r_in = u2
            .try_astype(Dtype::F32)?
            .try_rms_norm(&unit_d_f32, eps)?
            .try_binary(&inv_sqrt_d, BinaryOp::Mul)?
            .try_binary(&self.router_scale, BinaryOp::Mul)?;
        let logits = self.router.forward_with(&r_in, MatmulImpl::Exact)?;
        route(&logits, top_k, true, dt)
    }
}

/// Per-layer Gemma 4 norms, optional MoE branch, and optional output scalar beyond [`crate::nn::Block`].
#[derive(Clone)]
pub struct Gemma4LayerExtra {
    pub head_dim: usize,
    pub num_kv_heads: usize,
    pub has_v_proj: bool,
    pub mlp_intermediate: usize,
    /// `blk.{i}.post_attention_norm.weight` (`[D]`).
    pub post_attn_norm: RmsNorm,
    /// `blk.{i}.post_ffw_norm.weight` (`[D]`).
    pub post_ffn_norm: RmsNorm,
    /// Optional `blk.{i}.layer_output_scale.weight` (`F32 [1]`).
    pub layer_output_scale: Option<Array>,
    /// Optional parallel MoE branch (`Some` on `26B-A4B`, `None` on dense `31B` / `E4B` / `E2B`).
    pub moe: Option<Gemma4MoeBranch>,
    /// Optional Stage B Per-Layer Embedding weights (`Some` when `hidden_size_per_layer_input > 0`).
    pub ple: Option<Gemma4LayerPle>,
}

/// Extra Gemma 4 configuration, topology, optional PLE, proportional `rope_freqs`, and per-layer weights.
#[derive(Clone)]
pub struct Gemma4Extra {
    pub config: Gemma4Config,
    pub topology: Gemma4Topology,
    pub ple: Option<Gemma4Ple>,
    /// `rope_freqs.weight` (`F32 [head_dim_global / 2]`) applied to global (`!is_swa`) layers.
    pub rope_freqs_global: Option<Vec<f32>>,
    pub layers: Vec<Gemma4LayerExtra>,
}

/// Adjust [`KvEstimate`] for Gemma 4's heterogeneous SWA (`head_dim_swa`, `H_kv_swa`) and global
/// (`head_dim_global`, `H_kv_global`) KV cache layers.
#[allow(clippy::too_many_arguments)]
pub(crate) fn adjust_kv_estimate(
    est: &mut KvEstimate,
    g4: &Gemma4Extra,
    c: &Config,
    dt: Dtype,
    device: Device,
    attn: AttnImpl,
    prompt: usize,
    context: usize,
    reserve: usize,
    config: &KvCacheConfig,
    usage: KvUse,
) {
    let mut n_swa = 0usize;
    let mut hkv_swa = 0usize;
    let mut n_glo = 0usize;
    let mut hkv_glo = 0usize;
    for (i, &swa) in g4.config.is_swa[..g4.topology.cache_layers].iter().enumerate() {
        if swa {
            n_swa += 1;
            hkv_swa = g4.config.num_kv_heads_per_layer[i];
        } else {
            n_glo += 1;
            hkv_glo = g4.config.num_kv_heads_per_layer[i];
        }
    }
    let swa_dims = KvDims {
        layers: n_swa,
        heads: c.num_heads,
        kv_heads: hkv_swa.max(1),
        head_dim: g4.config.head_dim_swa,
        dt,
        device,
        attn,
    };
    let e_swa = crate::kvcache::estimate_reserved(&swa_dims, prompt, context, reserve, config, usage);
    let swa_scratch = if device == Device::Gpu && g4.config.sliding_window > 0 && config.window.is_none() && config.quant.is_none() {
        let align_pad = if attn == AttnImpl::Flash { 127 } else { 255 };
        let call_max = config.chunk().unwrap_or(if usage == KvUse::PromptThenDecode { prompt } else { context }).max(1);
        let swa_ctx = context.min(g4.config.sliding_window.saturating_add(align_pad).saturating_add(call_max));
        let swa_usage = if prompt > swa_ctx { KvUse::MultiTurn } else { usage };
        crate::kvcache::estimate(&swa_dims, prompt.min(swa_ctx), swa_ctx, config, swa_usage).attention_scratch_bytes
    } else {
        e_swa.attention_scratch_bytes
    };
    let e_glo = crate::kvcache::estimate_reserved(
        &KvDims {
            layers: n_glo,
            heads: c.num_heads,
            kv_heads: hkv_glo.max(1),
            head_dim: g4.config.head_dim_global,
            dt,
            device,
            attn,
        },
        prompt,
        context,
        reserve,
        config,
        usage,
    );
    est.bytes_per_token = (if n_swa > 0 { e_swa.bytes_per_token } else { 0 }) + (if n_glo > 0 { e_glo.bytes_per_token } else { 0 });
    est.bytes = (if n_swa > 0 { e_swa.bytes } else { 0 }) + (if n_glo > 0 { e_glo.bytes } else { 0 });
    est.growth_bytes = (if n_swa > 0 { e_swa.growth_bytes } else { 0 }) + (if n_glo > 0 { e_glo.growth_bytes } else { 0 });
    est.checkpoint_bytes = (if n_swa > 0 { e_swa.checkpoint_bytes } else { 0 }) + (if n_glo > 0 { e_glo.checkpoint_bytes } else { 0 });
    est.transient_bytes = (if n_swa > 0 { e_swa.transient_bytes } else { 0 }).max(if n_glo > 0 { e_glo.transient_bytes } else { 0 });
    est.attention_scratch_bytes = (if n_swa > 0 { swa_scratch } else { 0 })
        .max(if n_glo > 0 { e_glo.attention_scratch_bytes } else { 0 });
    est.peak_bytes = est
        .bytes
        .saturating_add(est.growth_bytes)
        .saturating_add(est.checkpoint_bytes)
        .saturating_add(est.transient_bytes)
        .saturating_add(est.attention_scratch_bytes);
}

/// Gemma 4 decoder hidden forward returning pre-final-norm `[b * T, hidden_size]`.
pub(crate) fn forward_hidden(
    model: &LlamaModel,
    g4: &Gemma4Extra,
    tokens: &[u32],
    b: usize,
    cache: Option<&mut KvCache>,
    rope_len: Option<u64>,
) -> Result<Array> {
    Ok(forward_hidden_tapped(model, g4, tokens, b, cache, rope_len, None)?.0)
}

/// Gemma 4 decoder hidden forward with optional `(stop_at, tap_mask, pre_mlp)` residual tapping.
#[allow(clippy::too_many_arguments)]
pub(crate) fn forward_hidden_tapped(
    model: &LlamaModel,
    g4: &Gemma4Extra,
    tokens: &[u32],
    b: usize,
    cache: Option<&mut KvCache>,
    rope_len: Option<u64>,
    tap: Option<(usize, &[bool], bool)>,
) -> Result<(Array, Vec<Option<Array>>)> {
    let checkpoint = crate::checkpoint::enabled(model);
    if checkpoint && g4.config.has_ple_or_kv_sharing() {
        return Err(Error::Unsupported(
            "gemma4: activation checkpointing (--grad-checkpoint / --checkpoint-every) is not yet supported on PLE or KV-sharing Gemma 4 variants (pass --checkpoint-every 0 to train uncheckpointed)".into(),
        ));
    }
    let has_swa = g4.config.sliding_window > 0 && g4.config.is_swa.iter().any(|&s| s);
    let any_large_hd = g4.layers.iter().any(|l| l.head_dim > 256);
    if (has_swa || any_large_hd)
        && let Some(ca) = cache.as_deref()
        && (ca.config().window.is_some() || ca.config().quant.is_some())
    {
        return Err(Error::Unsupported(
            "Gemma 4 heterogeneous SWA / global-512 attention does not support --kv-window or --kv-quant cache overrides".into(),
        ));
    }
    let c = &model.config;
    let t = tokens.len() / b;
    let n = model.layers.len();
    let n_kv = g4.topology.cache_layers;
    if g4.layers.len() != n || g4.config.is_swa.len() != n || g4.topology.kv_slot.len() != n {
        return Err(Error::Internal("Gemma 4 extra layer count mismatch".into()));
    }
    if cache.is_some() && b > 1 && g4.config.has_ple_or_kv_sharing() {
        return Err(Error::Unsupported(
            "Gemma 4 PLE / KV-sharing model does not support batched decode (B > 1) in this build: use B = 1".into(),
        ));
    }
    let (stop_at, pre_mlp) = tap.map_or((n.saturating_sub(1), false), |(s, _, pm)| (s, pm));
    let offset = cache.as_deref().map_or(0, KvCache::len);
    if let Some(ca) = cache.as_deref() {
        if ca.num_layers() != n_kv {
            return Err(Error::InvalidArgument(format!("cache has {} layers, model {n_kv}", ca.num_layers())));
        }
        if stop_at + 1 < n_kv {
            return Err(Error::InvalidArgument(format!(
                "cached Gemma 4 tapped forward stop_at {stop_at} < donor layers {n_kv}"
            )));
        }
        if offset > 0 {
            for i in 0..n_kv {
                if ca.stores(i).is_none() {
                    return Err(Error::Internal(format!("Gemma 4 donor KV slot {i} missing at cache len {offset}")));
                }
            }
        }
    }
    let need = offset + t;
    let dev = model.device;
    let off32 = u32::try_from(offset).map_err(|_| Error::Unsupported("context beyond 2^32 tokens".into()))?;
    let swa_w = u32::try_from(g4.config.sliding_window).map_err(|_| Error::Unsupported("sliding_window beyond 2^32".into()))?;
    let end = rope_len.unwrap_or(need as u64);

    let rope_swa = if g4.config.is_swa.iter().any(|&s| s) {
        Some(crate::rope::scaled_tables(off32, t, g4.config.head_dim_swa, g4.config.rope_freq_base_swa, &c.rope_scaling, end, dev)?)
    } else {
        None
    };
    let rope_glo = if g4.config.is_swa.iter().any(|&s| !s) {
        Some(scaled_tables_with_freqs(
            off32,
            t,
            g4.config.head_dim_global,
            g4.config.rope_freq_base_global,
            &c.rope_scaling,
            g4.rope_freqs_global.as_deref(),
            end,
            dev,
        )?)
    } else {
        None
    };

    // Post-embedding sqrt(D) scaling (docs/FP_CONTRACT_GEMMA4.md §2.2)
    let tokens_in = tokens;
    let model_toks = crate::qwen4::mm::model_tokens(model, tokens)?;
    let tokens: &[u32] = &model_toks;
    let emb = model.embed.forward(tokens, dev)?.try_reshape(&[b, t, c.hidden_size])?;
    let dt = emb.dtype();
    let sqrt_d = reference::ops::sqrt(c.hidden_size as f32);
    let mut x = emb
        .try_astype(Dtype::F32)?
        .try_binary(&Array::scalar(sqrt_d, dev)?, BinaryOp::Mul)?
        .try_astype(dt)?;
    // image rows (docs/VISION.md §5.3): projector rows, not scaled, decoded non-causally
    let img_spans = image_spans(model, tokens_in)?;
    if !img_spans.is_empty() {
        if b != 1 {
            return Err(Error::Unsupported("image tokens in a padded multi-sequence Gemma 4 forward".into()));
        }
        x = crate::qwen4::mm::splice_rows(model, tokens_in, &x.try_reshape(&[t, c.hidden_size])?)?.try_reshape(&[b, t, c.hidden_size])?;
    }

    // Stage A Per-Layer Embeddings precomputed once before layer 0 (docs/FP_CONTRACT_GEMMA4.md §3.5.1).
    let ple_all = match &g4.ple {
        None => None,
        Some(ple) => {
            let t_all = ple.table.gather_tokens(tokens_in, b, n, ple.dim, Some(ple.s_p), dt, dev)?;
            let mm_a = if pre_mlp { MatmulImpl::Exact } else { model.effective_matmul() };
            let proj = ple.model_projection.forward_with(&x, mm_a)?.try_reshape(&[b, t, n, ple.dim])?;
            let proj_scaled = proj.try_astype(Dtype::F32)?.try_binary(&Array::scalar(ple.s_ctx, dev)?, BinaryOp::Mul)?.try_astype(dt)?;
            let ctx = ple.projection_norm.forward(&proj_scaled)?;
            Some(ctx.try_astype(Dtype::F32)?.try_binary(&t_all.try_astype(Dtype::F32)?, BinaryOp::Add)?.try_binary(&Array::scalar(ple.s_comb, dev)?, BinaryOp::Mul)?.try_astype(dt)?)
        }
    };

    let unit_v_swa = Array::scalar(1.0, dev)?.try_astype(dt)?.try_broadcast_to(&[g4.config.head_dim_swa])?;
    let unit_v_glo = Array::scalar(1.0, dev)?.try_astype(dt)?.try_broadcast_to(&[g4.config.head_dim_global])?;
    let unit_d_f32 = Array::scalar(1.0, dev)?.try_broadcast_to(&[c.hidden_size])?;
    let inv_sqrt_d = Array::scalar(reference::ops::div(1.0, sqrt_d), dev)?;

    steer::check(&model.steer, n, b)?;
    let env = Gemma4Env {
        b, t, offset, off32, need, end: end as usize, swa_w, dt, pre_mlp,
        rope_swa, rope_glo, unit_v_swa, unit_v_glo, unit_d_f32, inv_sqrt_d, img_spans, ple_all,
    };
    if tap.is_none() && cache.is_none() && checkpoint {
        // Per-N-layer activation checkpointing (docs/FP_CONTRACT_GRAD_CHECKPOINT.md §1): each
        // chunk replays its Gemma 4 layers from the chunk input residual in backward.
        let every = model.checkpoint_every.max(1);
        let mut lo = 0;
        while lo < n {
            let hi = (lo + every).min(n);
            let x_in = x.clone();
            let mut xc = x;
            let mut dummy = Vec::new();
            let mut next_h = None;
            for i in lo..hi {
                xc = gemma4_layer(model, g4, &env, &xc, i, None, &mut dummy, &mut next_h, hi, false)?.0;
            }
            let env_c = env.clone();
            crate::checkpoint::register_chunk(model, lo, hi, &x_in, &xc, move |snap, xin| {
                let g4c = snap.gemma4.as_deref().ok_or_else(|| Error::Internal("checkpoint replay lost Gemma 4 extra".into()))?;
                let mut y = xin.clone();
                let mut dummy = Vec::new();
                let mut next_h = None;
                for i in lo..hi {
                    y = gemma4_layer(snap, g4c, &env_c, &y, i, None, &mut dummy, &mut next_h, hi, false)?.0;
                }
                Ok(y)
            })?;
            x = xc;
            lo = hi;
        }
        return Ok((x.try_reshape(&[b * t, c.hidden_size])?, vec![None; n]));
    }
    let mut new_kv = Vec::with_capacity(n_kv);
    let new_lin = vec![None; n_kv];
    let mut captured: Vec<Option<Array>> = vec![None; n];
    let last_layer = stop_at.min(n.saturating_sub(1));
    let chain_end = if pre_mlp { 0 } else { last_layer + 1 };
    let mut next_h: Option<Array> = None;
    for i in 0..=last_layer {
        let (x_out, h_mlp) = gemma4_layer(model, g4, &env, &x, i, cache.as_deref(), &mut new_kv, &mut next_h, chain_end, pre_mlp && i == stop_at)?;
        x = x_out;
        if pre_mlp {
            if let Some((_, mask, _)) = tap
                && mask[i]
            {
                captured[i] = Some(h_mlp.try_reshape(&[b * t, c.hidden_size])?);
            }
            if i == stop_at {
                break;
            }
        } else if let Some((_, mask, _)) = tap
            && mask[i]
        {
            captured[i] = Some(x.try_reshape(&[b * t, c.hidden_size])?);
        }
    }
    if let Some(ca) = cache {
        ca.commit(new_kv, new_lin, t);
    }
    Ok((x.try_reshape(&[b * t, c.hidden_size])?, captured))
}

/// Environment of one Gemma 4 decoder layer call (shared by the forward loop and checkpoint
/// replay: `docs/FP_CONTRACT_GRAD_CHECKPOINT.md` §1).
#[derive(Clone)]
pub(crate) struct Gemma4Env {
    b: usize, t: usize, offset: usize, off32: u32, need: usize, end: usize, swa_w: u32, dt: Dtype,
    /// `pre_mlp` tap mode (WSP MoE routing probes): Exact matmul tier and unfused post-attn norms.
    pre_mlp: bool,
    rope_swa: Option<(Array, Array)>, rope_glo: Option<(Array, Array)>,
    unit_v_swa: Array, unit_v_glo: Array, unit_d_f32: Array, inv_sqrt_d: Array,
    img_spans: Vec<(usize, usize)>, ple_all: Option<Array>,
}

/// One Gemma 4 decoder layer: SWA / global `k_eq_v` attention, post-attention norm pair, dense
/// GeGLU branch + optional pre-router MoE branch, output scale, and residual steering hook.
/// Returns `(x_out, h_mlp)` where `h_mlp` is the normed pre-MLP state `post_attn_norm(u)` used by
/// the `pre_mlp` tap probes; with `env.pre_mlp && stop_pre_mlp` the FFN branch is skipped.
#[allow(clippy::too_many_arguments)]
fn gemma4_layer(
    model: &LlamaModel,
    g4: &Gemma4Extra,
    env: &Gemma4Env,
    x: &Array,
    i: usize,
    cache: Option<&KvCache>,
    new_kv: &mut crate::kvcache::NewKv,
    next_h: &mut Option<Array>,
    chain_end: usize,
    stop_pre_mlp: bool,
) -> Result<(Array, Array)> {
    let c = &model.config;
    let layer = &model.layers[i];
    let gl = &g4.layers[i];
    let (b, t, offset, dt) = (env.b, env.t, env.offset, env.dt);
    let mm = if env.pre_mlp { MatmulImpl::Exact } else { model.effective_matmul() };
    let lora_ad = model.active_adapter();
    let lora = |m: crate::lora::Module| lora_ad.get(i, m);
    use crate::lora::Module as M;
    let Mixer::Attention(a) = &layer.mixer else {
        return Err(Error::Internal("Gemma 4 layer has non-attention mixer".into()));
    };
    let (hd, hkv) = (gl.head_dim, gl.num_kv_heads);
    let h_in = match next_h.take() {
        Some(h) => h,
        None => layer.input_norm.forward(x)?,
    };
    let is_swa = g4.config.is_swa[i];
    let window = if is_swa { env.swa_w } else { 0 };
    let (cos, sin) = if is_swa {
        env.rope_swa.as_ref().ok_or_else(|| Error::Internal("missing SWA RoPE tables".into()))?
    } else {
        env.rope_glo.as_ref().ok_or_else(|| Error::Internal("missing global RoPE tables".into()))?
    };
    let q_norm = a.q_norm.as_ref().ok_or_else(|| Error::Internal("Gemma 4 missing q_norm".into()))?;
    let is_shared = i >= g4.topology.cache_layers;

    let fast_qkv = !env.pre_mlp && model.exec_mode == crate::ExecMode::Fast;
    let o = if is_shared {
        let q_only = crate::lora::adapt_all(a.qkv.forward_with(&h_in, mm)?, &h_in, &[lora(M::Q)])?;
        let [yq] = q_only.as_slice() else { return Err(Error::Internal("shared-KV q yields one output".into())) };
        let q = yq.try_gemma4_q_norm_rope(fast_qkv, &q_norm.weight, q_norm.eps, cos, sin, b, t, c.num_heads, hd)?;
        let donor = g4.topology.kv_slot[i];
        let (kb, vb) = new_kv.get(donor).and_then(Option::as_ref).ok_or_else(|| Error::Internal(format!("Gemma 4 missing donor KV slot {donor} for shared layer {i}")))?;
        match cache {
            None => { let (ka, va) = crate::kvcache::tq4::single_planes_for_vision(kb, vb)?; image_rows_noncausal(AttnImpl::Exact.attend(&q, ka, va, 1.0, AttnMask::Causal { offset: env.off32, window })?, &q, ka, va, &env.img_spans, offset, window)? }
            Some(ca) => {
                let o = ca.attend_readonly(donor as u32, &q, kb, vb, t, 1.0, window, model.attn_impl, model.exec_mode == crate::ExecMode::Fast)?;
                if env.img_spans.is_empty() { o } else { let (ka, va) = crate::kvcache::tq4::single_planes_for_vision(kb, vb)?; image_rows_noncausal(o, &q, &ka.try_slice(2, 0, env.need)?, &va.try_slice(2, 0, env.need)?, &env.img_spans, offset, window)? }
            }
        }
    } else {
        let (yq, yk, yv) = if gl.has_v_proj {
            let qkv = crate::lora::adapt_all(a.qkv.forward_with(&h_in, mm)?, &h_in, &[lora(M::Q), lora(M::K), lora(M::V)])?;
            let [yq, yk, yv] = qkv.as_slice() else { return Err(Error::Internal("SWA qkv yields three outputs".into())) };
            (yq.clone(), yk.clone(), yv.clone())
        } else {
            let qk = crate::lora::adapt_all(a.qkv.forward_with(&h_in, mm)?, &h_in, &[lora(M::Q), lora(M::K)])?;
            let [yq, yk] = qk.as_slice() else { return Err(Error::Internal("k_eq_v qk yields two outputs".into())) };
            (yq.clone(), yk.clone(), yk.clone())
        };
        let k_norm = a.k_norm.as_ref().ok_or_else(|| Error::Internal("Gemma 4 missing k_norm".into()))?;
        let unit_v = if is_swa { &env.unit_v_swa } else { &env.unit_v_glo };
        let (q, k, v) = yq.try_gemma4_qkv_norm_rope(fast_qkv, &yk, &yv, &q_norm.weight, &k_norm.weight, unit_v, cos, sin, (b, t, c.num_heads, hkv, hd), (q_norm.eps, k_norm.eps, c.rms_norm_eps))?;
        match cache {
            None => {
                let o = image_rows_noncausal(AttnImpl::Exact.attend(&q, &k, &v, 1.0, AttnMask::Causal { offset: env.off32, window })?, &q, &k, &v, &env.img_spans, offset, window)?;
                if g4.config.num_kv_shared_layers > 0 { new_kv.push(Some((crate::kvcache::KvPlane::Single(k), crate::kvcache::KvPlane::Single(v)))); }
                o
            }
            Some(ca) => {
                let (o, kv) = ca.attend_window_mode(i, &q, &k, &v, 1.0, window, model.attn_impl, model.exec_mode == crate::ExecMode::Fast)?;
                let o = if env.img_spans.is_empty() { o } else { let (ka, va) = crate::kvcache::tq4::single_planes_for_vision(&kv.0, &kv.1)?; image_rows_noncausal(o, &q, &ka.try_slice(2, 0, env.need)?, &va.try_slice(2, 0, env.need)?, &env.img_spans, offset, window)? };
                new_kv.push(Some(kv));
                o
            }
        }
    };
    let o = o.try_transpose(&[0, 2, 1, 3])?.try_reshape(&[b, t, c.num_heads * hd])?;
    let yo = crate::lora::linear_adapted(&a.o, &o, lora(M::O), mm)?;
    let fast = !env.pre_mlp && model.exec_mode == crate::ExecMode::Fast;
    let (u, h_mlp, moe_norms) = post_attn_norms(
        model,
        gl,
        &layer.post_attn_norm,
        &yo,
        x,
        c.rms_norm_eps,
        g4.config.num_experts_per_tok,
        env.pre_mlp,
    )?;
    if env.pre_mlp && stop_pre_mlp {
        // `pre_mlp` tap at `stop_at`: return the normed pre-MLP state and skip the FFN branch
        // and steering hook (the caller breaks after capturing `h_mlp`).
        return Ok((u, h_mlp));
    }

    // Dense GeGLU branch (Block.mlp)
    let FeedForward::Dense(mlp) = &layer.mlp else {
        return Err(Error::Internal("Gemma 4 Block.mlp must be Dense".into()));
    };
    let act_mlp = if lora(M::Gate).is_none()
        && lora(M::Up).is_none()
        && let Some(fused) = mlp.gate_up.try_fast_gguf_act(&h_mlp, true, mm)?
    {
        fused
    } else {
        let gu = crate::lora::adapt_all(mlp.gate_up.forward_with(&h_mlp, mm)?, &h_mlp, &[lora(M::Gate), lora(M::Up)])?;
        let [yg, yu] = gu.as_slice() else {
            return Err(Error::Internal("gate_up yields two outputs".into()));
        };
        geglu(yg, yu)?
    };
    let yd_mlp = crate::lora::linear_adapted(&mlp.down, &act_mlp, lora(M::Down), mm)?;

    let z = match (&gl.moe, &gl.ple) {
        (Some(moe), None) => {
            let _reap_blk = crate::prune::reap_collect::enter_block(i);
            let next_norm = (fast && i + 1 < chain_end && model.steer.is_none()).then(|| &model.layers[i + 1].input_norm);
            let (z, h_nxt) = run_gemma4_moe_and_post_ffn_norms(
                fast, gl, moe, &yd_mlp, &u, b * t, c.hidden_size, c.rms_norm_eps,
                g4.config.num_experts_per_tok, &env.unit_d_f32, &env.inv_sqrt_d, mm, moe_norms, next_norm,
            )?;
            *next_h = h_nxt;
            z
        }
        _ => {
            let y_ffn = match &gl.moe {
                None => gl.post_ffn_norm.forward(&yd_mlp)?,
                Some(moe) => {
                    let _reap_blk = crate::prune::reap_collect::enter_block(i);
                    let y1 = moe.post_ffw_norm_1.forward(&yd_mlp)?;
                    let y2 = run_gemma4_moe_mode(
                        moe, &u, b * t, c.hidden_size, c.rms_norm_eps, g4.config.num_experts_per_tok,
                        &env.unit_d_f32, &env.inv_sqrt_d, mm, moe_norms, fast,
                    )?;
                    gl.post_ffn_norm.forward(&y1.try_binary(&y2, BinaryOp::Add)?)?
                }
            };
            let mut z = u.try_binary(&y_ffn, BinaryOp::Add)?;
            if let Some(lple) = &gl.ple {
                let ple_all = env.ple_all.as_ref().ok_or_else(|| Error::Internal("missing Gemma 4 Stage A PLE".into()))?;
                let ple_i = ple_all.try_slice(2, i, i + 1)?.try_reshape(&[b, t, lple.input_gate.out_features()])?;
                let gated = geglu(&lple.input_gate.forward_with(&z, mm)?, &ple_i)?;
                let proj = lple.projection.forward_with(&gated, mm)?;
                let normed = lple.post_norm.forward(&proj)?;
                z = z.try_binary(&normed, BinaryOp::Add)?;
            }
            if let Some(ls) = &gl.layer_output_scale {
                z = z.try_astype(Dtype::F32)?.try_binary(ls, BinaryOp::Mul)?.try_astype(dt)?;
            }
            z
        }
    };
    let x = steer::hook(&model.steer, i, z, offset, env.end)?;
    Ok((x, h_mlp))
}

/// The chunk-relative `[start, end)` of each image in `tokens`; an image must lie wholly inside
/// one forward (its rows attend to each other in both directions).
pub(super) fn image_spans(model: &LlamaModel, tokens: &[u32]) -> Result<Vec<(usize, usize)>> {
    let mut v = Vec::new();
    for (a, e, h) in crate::vision::media::image_runs(tokens)? {
        let n = model.media.as_ref().ok_or_else(|| Error::InvalidArgument(crate::vision::media::NO_PROJECTOR.into()))?.get(h)?.n_tokens();
        if e - a != n {
            return Err(Error::Unsupported("an image split across Gemma 4 forward calls (its block is decoded non-causally)".into()));
        }
        v.push((a, e));
    }
    Ok(v)
}

/// Recompute the attention rows of each image span with the image block visible in both
/// directions (the reference decodes Gemma 4 26B image tokens non-causally): row `r` at kv index
/// `p` sees key `j` iff `j < offset + end` and (`j <= p` or `j` in the image), and, on sliding-window
/// layers, `p - j < window` for `j <= p`. `k` / `v` hold every key `0 .. offset + T`; F32 maths.
fn image_rows_noncausal(o: Array, q: &Array, k: &Array, v: &Array, spans: &[(usize, usize)], offset: usize, window: u32) -> Result<Array> {
    if spans.is_empty() {
        return Ok(o);
    }
    let (t, need, dev) = (q.shape()[2], k.shape()[2], q.device());
    let mut parts = Vec::new();
    let mut prev = 0;
    for &(ra, re) in spans {
        let n = re - ra;
        let mut bias = vec![f32::NEG_INFINITY; n * need];
        for r in 0..n {
            let p = offset + ra + r;
            for j in 0..(offset + re).min(need) {
                let in_window = window == 0 || j > p || p - j < window as usize;
                if (j <= p || j >= offset + ra) && in_window {
                    bias[r * need + j] = 0.0;
                }
            }
        }
        let bias = Array::from_slice(&bias, &[1, 1, n, need], dev)?;
        let rows = crate::bert::ops::bidirectional_attention(&q.try_slice(2, ra, re)?, k, v, 1.0, AttnMask::None, Some(&bias), None)?;
        if ra > prev {
            parts.push(o.try_slice(2, prev, ra)?);
        }
        parts.push(rows);
        prev = re;
    }
    if prev < t {
        parts.push(o.try_slice(2, prev, t)?);
    }
    let refs: Vec<&Array> = parts.iter().collect();
    Array::try_concatenate(&refs, 2)
}
