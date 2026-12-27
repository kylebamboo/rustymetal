//! End-to-end GLM-5.3 / `Glm5Next` / `GlmMoeDsa` hybrid decoder model:
//! - 3:1 KDA (Kimi Delta Attention) + DSA (Dynamic Sparse MLA with `index_kpool=4`) layers
//! - 4-stream Manifold-Constrained Hyper-Connections (mHC, 20-iter Sinkhorn-Knopp)
//! - Hybrid `KvCache` reusing `linear` (KDA recurrent state), `mla_kv` (compressed latent KV),
//!   and `qwen4_idx_k` / `qwen4_idx_pool` (indexer key caches), with full atomic checkpointing.

use super::{DsaIndexShareCache, dsa_sparse_mla, mhc_pre_mix_mode, mhc_sinkhorn_post_mix_mode};
use crate::deepseek2::{DeepSeek2Config, MlaQueryProj};
use crate::kvcache::{KvCache, NewLinear};
use crate::nn::{FeedForward, Linear, LlamaModel, RmsNorm};
use crate::{Array, BinaryOp, Dtype, Error, Result};

/// Per-layer mixer type in a `Glm5Next` / `GlmMoeDsa` model.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Glm5LayerKind {
    /// Kimi Delta Attention (channel-wise diagonal decay linear attention).
    Kda,
    /// Dynamic Sparse Multi-head Latent Attention (MLA + optional KPool-DSA indexer).
    Dsa,
}

/// Hyper-parameters of a `Glm5Next` / `GlmMoeDsa` hybrid decoder.
#[derive(Clone, Debug, PartialEq)]
pub struct Glm5Config {
    /// Underlying MLA dimensions (`q_lora_rank`, `kv_lora_rank`, `d_nope`, `d_r`, `d_v`, `H`).
    pub mla: DeepSeek2Config,
    /// Per-layer mixer schedule (e.g. 3:1 KDA:DSA for GLM-5.3-Flash, or all-DSA for `glm_moe_dsa`).
    pub layer_types: Vec<Glm5LayerKind>,
    /// Number of mHC residual streams (`4` for GLM-5.3 4-stream mHC; `1` = standard single stream).
    pub hc_mult: usize,
    /// Sinkhorn-Knopp normalization iterations for mHC (`20` by default).
    pub mhc_sinkhorn_iters: usize,
    /// DSA Lightning Indexer head count (`0` disables indexer -> full MLA).
    pub index_num_heads: usize,
    /// DSA Lightning Indexer head dimension.
    pub index_head_dim: usize,
    /// DSA Lightning Indexer rotary dimension (`0 < index_rope_dim <= index_head_dim`, even).
    pub index_rope_dim: usize,
    /// Interleaved (`true`, GLM-5.4) vs NeoX split-half (`false`, GLM-5.3) indexer RoPE.
    pub index_rope_traditional: bool,
    /// Rotate trailing `[head_dim - rope_dim..head_dim]` when `true`, else leading `[0..rope_dim]`.
    pub index_rope_at_tail: bool,
    /// Epsilon for biased `LayerNorm` on `indexer_k_norm` (default `1e-6`).
    pub index_k_norm_eps: f32,
    /// Multiplicative scale applied to indexer `head_weights` in `F32` (default `1.0`).
    pub index_weights_scale: f32,
    /// Multiplicative scale applied to raw `Q · K^T` indexer scores in `F32` before ReLU
    /// (default `1.0`; `128^-0.5` on GLM-5.4 `glm_loop`).
    pub index_score_scale: f32,
    /// Post-RoPE normalized Walsh-Hadamard transform on full-width indexer `Q`/`K` (`true` on `glm_loop`).
    pub index_hadamard: bool,
    /// DSA sparse attention top-k token budget.
    pub index_topk: usize,
    /// DSA KPool compression factor (default `4`).
    pub index_kpool: usize,
    /// Always append incomplete local tail tokens when `index_kpool > 1`.
    pub index_kpool_always_select_tail: bool,
    /// Reuse base step's DSA top-k indices across MTP draft/verify iterations.
    pub index_share_for_mtp_iteration: bool,
    /// Optional per-layer `IndexShare` group id (`Some(gid)` shares top-k across layers in group).
    pub index_share_groups: Vec<Option<usize>>,
    /// KDA linear-attention head counts, dimensions, and depthwise conv kernel width.
    pub kda_num_k_heads: usize,
    pub kda_num_v_heads: usize,
    pub kda_head_k_dim: usize,
    pub kda_head_v_dim: usize,
    pub kda_conv_kernel: usize,
    /// MLA layers apply no rotary embedding (Kimi-Linear: `mla_use_nope`); the rope slice of the
    /// query and the shared key passes through unrotated.
    pub mla_nope: bool,
    /// Optional looped-core configuration (`Some(...)` on GLM-5.4 `glm_loop`, `None` otherwise).
    pub loop_cfg: Option<super::loop_core::Glm5LoopConfig>,
}

impl Glm5Config {
    /// Default 3:1 KDA:DSA layer schedule (every 4th layer starting at index 3 is DSA).
    pub fn default_schedule(num_layers: usize, full_attn_interval: usize) -> Vec<Glm5LayerKind> {
        let interval = full_attn_interval.max(1);
        (0..num_layers)
            .map(|i| if (i + 1) % interval == 0 { Glm5LayerKind::Dsa } else { Glm5LayerKind::Kda })
            .collect()
    }

    /// Logical KV cache slot count (`num_layers` when unlooped, `106` for `78`-layer GLM-5.4 loop).
    pub fn cache_slots(&self, num_layers: usize) -> usize {
        match &self.loop_cfg {
            Some(lc) => lc.cache_slots(num_layers),
            None => num_layers,
        }
    }

    /// Map a logical KV cache slot back to its physical layer index, matching
    /// [`super::loop_core::exec_schedule`] (`Prelude -> loop_cycles * Core -> Coda`).
    pub(crate) fn physical_layer_for_slot(&self, slot: usize, num_layers: usize) -> usize {
        if let Some(lc) = &self.loop_cfg {
            let core_len = lc.core_len();
            if core_len > 0 {
                let coda_base = lc.loop_start.saturating_add(lc.loop_cycles.saturating_mul(core_len));
                return if slot < lc.loop_start {
                    slot
                } else if slot < coda_base {
                    lc.loop_start + (slot - lc.loop_start) % core_len
                } else {
                    (lc.loop_end + (slot - coda_base)).min(num_layers.saturating_sub(1))
                };
            }
        }
        if slot < num_layers {
            slot
        } else {
            slot % num_layers.max(1)
        }
    }
}

/// Per-sublayer 4-stream mHC mixing weights (`h_pre`, `h_post`, `h_res_logits`).
pub struct Glm5MhcWeights {
    /// Optional dynamic projection `[C -> 2 * n + n * n]` from mean-pooled stream hidden state.
    pub proj: Option<Linear>,
    /// Pre-mix bias `[n]` (`F32`; `sigmoid` produces `h_pre`).
    pub b_pre: Array,
    /// Post-mix bias `[n]` (`F32`; `2 * sigmoid` produces `h_post`).
    pub b_post: Array,
    /// Residual mixing logits bias `[n, n]` (`F32`; Sinkhorn-Knopp produces doubly-stochastic `H_res`).
    pub b_res: Array,
}

impl Glm5MhcWeights {
    /// Compute `(h_pre [B, T, n], h_post [B, T, n], h_res_logits [B, T, n, n])` in `F32`.
    pub(crate) fn coeffs(&self, x_streams: &Array, mm: crate::MatmulImpl) -> Result<(Array, Array, Array)> {
        let &[b, t, n, _c] = x_streams.shape() else {
            return Err(Error::Internal("Glm5MhcWeights: x_streams not 4-D".into()));
        };
        let dev = x_streams.device();
        let bp = self.b_pre.try_reshape(&[1, 1, n])?.try_astype(Dtype::F32)?;
        let bpost = self.b_post.try_reshape(&[1, 1, n])?.try_astype(Dtype::F32)?;
        let bres = self.b_res.try_reshape(&[1, 1, n, n])?.try_astype(Dtype::F32)?;

        let (pre_raw, post_raw, res_raw) = if let Some(proj) = &self.proj {
            let x_mean = x_streams.try_mean_axes(&[2], false)?; // [B, T, C]
            let dyn_p = proj.forward_with(&x_mean, mm)?.try_astype(Dtype::F32)?;
            let d_pre = dyn_p.try_slice(2, 0, n)?.try_binary(&bp, BinaryOp::Add)?;
            let d_post = dyn_p.try_slice(2, n, 2 * n)?.try_binary(&bpost, BinaryOp::Add)?;
            let d_res = dyn_p
                .try_slice(2, 2 * n, 2 * n + n * n)?
                .try_reshape(&[b, t, n, n])?
                .try_binary(&bres, BinaryOp::Add)?;
            (d_pre, d_post, d_res)
        } else {
            (
                bp.try_broadcast_to(&[b, t, n])?,
                bpost.try_broadcast_to(&[b, t, n])?,
                bres.try_broadcast_to(&[b, t, n, n])?,
            )
        };
        let h_pre = super::mix::sigmoid_f32(&pre_raw, dev)?;
        let two = Array::scalar(2.0f32, dev)?;
        let h_post = super::mix::sigmoid_f32(&post_raw, dev)?.try_binary(&two, BinaryOp::Mul)?;
        Ok((h_pre, h_post, res_raw))
    }
}

/// The q / k / v projections of a KDA block: one fused weight, or three (Kimi-Linear files mix
/// quantisation types between them, so they stay separate).
pub enum KdaQkv {
    Fused(Linear),
    Split { q: Linear, k: Linear, v: Linear },
}

impl KdaQkv {
    pub(crate) fn forward_with(&self, h: &Array, mm: crate::MatmulImpl) -> Result<Array> {
        match self {
            KdaQkv::Fused(l) => l.forward_with(h, mm),
            KdaQkv::Split { q, k, v } => {
                let (q, k, v) = (q.forward_with(h, mm)?, k.forward_with(h, mm)?, v.forward_with(h, mm)?);
                Array::try_concatenate(&[&q, &k, &v], 2)
            }
        }
    }

    /// The projection weights, in q, k, v order.
    pub fn linears(&self) -> Vec<&Linear> {
        match self {
            KdaQkv::Fused(l) => vec![l],
            KdaQkv::Split { q, k, v } => vec![q, k, v],
        }
    }
}

/// One Kimi Delta Attention (KDA) linear-attention sublayer.
pub struct Glm5KdaBlock {
    pub qkv: KdaQkv,
    pub conv_weight: Array,
    pub f_a: Linear,
    pub f_b: Linear,
    /// `A_log` (`exp` is the decay rate), or with [`Self::a_negated`] the stored `-exp(A_log)`.
    pub a_log: Array,
    /// `a_log` holds the already exponentiated, negated rate (Kimi-Linear GGUF `ssm_a`).
    pub a_negated: bool,
    pub dt_bias: Option<Array>,
    pub beta_proj: Linear,
    pub g_a: Linear,
    pub g_b: Option<Linear>,
    pub out_norm: RmsNorm,
    pub o_proj: Linear,
    pub hk: usize,
    pub hv: usize,
    pub dk: usize,
    pub dv: usize,
    pub conv_kernel: usize,
}

/// Normalization applied to DSA indexer keys (`k_norm`): RMSNorm (`GLM-5.3`) or biased
/// LayerNorm (`GLM-5.4` / `glm_moe_dsa`).
pub enum Glm5IdxNorm {
    Rms(RmsNorm),
    Layer { weight: Array, bias: Array, eps: f32 },
}

impl Glm5IdxNorm {
    /// Apply indexer key normalization in `F32` (`0-ULP` GPU == CPU).
    pub fn forward_f32(&self, x: &Array) -> Result<Array> {
        let x32 = x.try_astype(Dtype::F32)?;
        match self {
            Glm5IdxNorm::Rms(rn) => {
                let w = if rn.weight.dtype() != Dtype::F32 {
                    rn.weight.try_astype(Dtype::F32)?
                } else {
                    rn.weight.clone()
                };
                x32.try_rms_norm(&w, rn.eps)
            }
            Glm5IdxNorm::Layer { weight, bias, eps } => {
                let w = weight.try_astype(Dtype::F32)?;
                let b = bias.try_astype(Dtype::F32)?;
                x32.try_layer_norm(&w, &b, *eps)
            }
        }
    }
}

/// Lightning Indexer module attached to a DSA layer (`index_kpool=4` or `1`).
pub struct Glm5DsaIndexer {
    pub q_proj: Linear,
    pub k_proj: Linear,
    pub k_norm: Option<Glm5IdxNorm>,
    pub head_weights: Linear,
    pub num_heads: usize,
    pub head_dim: usize,
    pub topk: usize,
    pub kpool: usize,
    pub always_select_tail: bool,
    /// When `true`, `q_proj` consumes the normalized query-LoRA intermediate `q_resid`
    /// (`[B, T, q_lora_rank]`) instead of `h_in` (`[B, T, hidden_size]`).
    pub q_from_q_lora: bool,
    /// Multiplicative scale applied to `head_weights` in `F32` (default `1.0`).
    pub weights_scale: f32,
    /// Multiplicative scale applied to raw `Q · K^T` scores in `F32` before ReLU (default `1.0`).
    pub score_scale: f32,
    /// Post-RoPE normalized Walsh-Hadamard transform on full-width `Q`/`K` (`true` on `glm_loop`).
    pub hadamard: bool,
    /// Rotary channel count (`0 < rope_dim <= head_dim`, even; defaults to `head_dim`).
    pub rope_dim: usize,
    /// Interleaved (`true`) vs NeoX split-half (`false`) RoPE.
    pub rope_traditional: bool,
    /// Rotate trailing `[head_dim - rope_dim..head_dim]` if `true`, else leading `[0..rope_dim]`.
    pub rope_at_tail: bool,
}

/// One Dynamic Sparse MLA (DSA) attention sublayer.
pub struct Glm5DsaBlock {
    pub q_proj: MlaQueryProj,
    pub kv_a: Linear,
    pub kv_a_norm: RmsNorm,
    pub w_uk: Array,
    pub w_uv: Array,
    pub o_proj: Linear,
    pub indexer: Option<Glm5DsaIndexer>,
    pub share_group: Option<usize>,
}

/// Mixer of a single `Glm5Next` decoder layer.
pub enum Glm5Mixer {
    Kda(Box<Glm5KdaBlock>),
    Dsa(Box<Glm5DsaBlock>),
}

/// One decoder block in a `Glm5Next` / `GlmMoeDsa` model.
pub struct Glm5Layer {
    pub input_norm: RmsNorm,
    pub mixer: Glm5Mixer,
    pub attn_mhc: Option<Glm5MhcWeights>,
    pub post_attn_norm: RmsNorm,
    pub mlp: FeedForward,
    pub ffn_mhc: Option<Glm5MhcWeights>,
}

impl Glm5Layer {
    /// For a DSA/MLA layer, returns `Some(has_trained_indexer)`; returns `None` for KDA recurrent layers.
    pub(crate) fn dsa_indexer_present(&self) -> Option<bool> {
        match &self.mixer {
            Glm5Mixer::Kda(_) => None,
            Glm5Mixer::Dsa(dsa) => Some(dsa.indexer.is_some()),
        }
    }
}

/// Extra state carried by [`LlamaModel::glm5`].
pub struct Glm5Extra {
    pub config: Glm5Config,
    pub layers: Vec<Glm5Layer>,
    /// Optional loop-region exit gates (`loop_cycles` entries for `GlmLoop`, empty otherwise).
    pub loop_gates: Vec<super::loop_core::Glm5LoopGate>,
    /// Optional `Glm5Next` Multi-Token Prediction head (`blk.{L..L+N}.nextn`).
    pub mtp: Option<Box<super::mtp::Glm5MtpHead>>,
}

impl Glm5DsaIndexer {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn select_for_mtp(
        &self,
        h_in: &Array,
        q_resid: Option<&Array>,
        prev_k: Option<&Array>,
        offset: usize,
        rope_theta: f64,
        rope_scaling: &crate::rope::Scaling,
        rope_end: u64,
        mm: crate::MatmulImpl,
    ) -> Result<(Array, Array, Option<Array>)> {
        self.select_with_resid(h_in, q_resid, prev_k, offset, rope_theta, rope_scaling, rope_end, mm)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn select_with_resid(
        &self,
        h_in: &Array,
        q_resid: Option<&Array>,
        prev_k: Option<&Array>,
        offset: usize,
        rope_theta: f64,
        rope_scaling: &crate::rope::Scaling,
        rope_end: u64,
        mm: crate::MatmulImpl,
    ) -> Result<(Array, Array, Option<Array>)> {
        super::mix::indexer_select(self, h_in, q_resid, prev_k, offset, rope_theta, rope_scaling, rope_end, mm)
    }
}

impl LlamaModel {
    /// Name of the architecture running on the shared hybrid decoder, for refusal messages:
    /// `Kimi-Linear` (NoPE MLA) or `GLM-5`.
    pub(crate) fn hybrid_arch_label(&self) -> &'static str {
        if self.glm5.as_deref().is_some_and(|g| g.config.mla_nope) { "Kimi-Linear" } else { "GLM-5" }
    }
}

/// Commit updated hybrid `Glm5Next` cache stores (`linear` for KDA + `mla_kv`/`idx_*` for DSA).
impl KvCache {
    /// Inspect slot `slot`'s GLM-5 DSA indexer key store, if populated.
    pub fn glm5_idx_store(&self, slot: usize) -> Option<&Array> {
        self.qwen4_idx_k.get(slot)?.as_ref()
    }

    /// Inspect slot `slot`'s GLM-5 DSA compressed KPool key store, if populated.
    pub fn glm5_idx_pool_store(&self, slot: usize) -> Option<&Array> {
        self.qwen4_idx_pool.get(slot)?.as_ref()
    }

    pub(crate) fn commit_glm5(
        &mut self,
        linear: NewLinear,
        mla_kv: Vec<Option<Array>>,
        idx_k: Vec<Option<Array>>,
        idx_pool: Vec<Option<Array>>,
        t: usize,
    ) -> Result<()> {
        let expected = self.mla_kv.len();
        for got in [linear.len(), mla_kv.len(), idx_k.len(), idx_pool.len()] {
            if got != expected {
                return Err(Error::InvalidArgument(format!(
                    "commit_glm5: expected {expected} cache slots, got {got}"
                )));
            }
        }
        self.linear = linear;
        self.mla_kv = mla_kv;
        self.qwen4_idx_k = idx_k;
        self.qwen4_idx_pool = idx_pool;
        self.spec_steps = None;
        self.len += t;
        Ok(())
    }
}

/// Forward pass of a `Glm5Next` / `GlmMoeDsa` / `GlmLoop` hybrid decoder (`[b * T, hidden_size]`).
pub(crate) fn forward_hidden(
    model: &LlamaModel,
    g5: &Glm5Extra,
    tokens: &[u32],
    b: usize,
    cache: Option<&mut KvCache>,
    rope_len: Option<u64>,
) -> Result<Array> {
    let (collapsed, _) = forward_hidden_until(model, g5, tokens, b, cache, rope_len, None, false)?;
    collapsed.try_reshape(&[b * (tokens.len() / b), model.config.hidden_size])
}

/// Run slots `0..stop_slot` of a `Glm5Next` / `GlmLoop` model strictly under `ExecMode::Exact`
/// (ephemeral KV, `MatmulImpl::Exact`, `fast = false`), returning 3-D `(x0 [B, T, D],
/// Option<x0_streams [B, T, hc_mult, D]>)`.
pub(crate) fn forward_prelude_exact(
    model: &LlamaModel,
    g5: &Glm5Extra,
    tokens: &[u32],
    b: usize,
    stop_slot: usize,
) -> Result<(Array, Option<Array>)> {
    let n_slots = g5.config.cache_slots(g5.layers.len());
    if stop_slot == 0 || stop_slot > n_slots {
        return Err(Error::InvalidArgument(format!(
            "wsp prelude: invalid slot {stop_slot} for {n_slots} slots"
        )));
    }
    forward_hidden_until(model, g5, tokens, b, None, None, Some(stop_slot), true)
}

#[allow(clippy::too_many_arguments)]
fn forward_hidden_until(
    model: &LlamaModel,
    g5: &Glm5Extra,
    tokens: &[u32],
    b: usize,
    cache: Option<&mut KvCache>,
    rope_len: Option<u64>,
    stop_slot: Option<usize>,
    force_exact: bool,
) -> Result<(Array, Option<Array>)> {
    let c = &model.config;
    let cfg = &g5.config;
    if let Some(lc) = &cfg.loop_cfg {
        lc.validate_exec(g5.layers.len(), cfg.hc_mult, g5.loop_gates.len())?;
    }
    let n_slots = cfg.cache_slots(g5.layers.len());
    if let Some(ca) = cache.as_deref() {
        if ca.poisoned {
            return Err(Error::Unsupported("glm5 forward: KV cache is poisoned".into()));
        }
        if ca.num_layers() != n_slots {
            return Err(Error::InvalidArgument(format!(
                "commit_glm5: expected {n_slots} cache slots, got {}",
                ca.num_layers()
            )));
        }
    }
    let dc = &cfg.mla;
    let t = tokens.len() / b;
    let dev = model.device;
    let offset = cache.as_deref().map_or(0, KvCache::len);
    let off32 = u32::try_from(offset).map_err(|_| Error::Unsupported("context beyond 2^32 tokens".into()))?;
    let end = rope_len.unwrap_or((offset + t) as u64);
    let (cos, sin) = crate::rope::scaled_tables(off32, t, dc.qk_rope_head_dim, c.rope_theta, &c.rope_scaling, end, dev)?;

    let emb = model.embed.forward(tokens, dev)?.try_reshape(&[b, t, c.hidden_size])?;
    let hc = cfg.hc_mult.max(1);
    let mut x_streams = emb
        .try_reshape(&[b, t, 1, c.hidden_size])?
        .try_broadcast_to(&[b, t, hc, c.hidden_size])?
        .try_contiguous()?;

    let mm = if force_exact { crate::MatmulImpl::Exact } else { model.effective_matmul() };
    let fast = !force_exact && model.exec_mode == crate::ExecMode::Fast;
    let capture_spec = cache.as_deref().is_some_and(|ca| ca.capture_spec_steps && t > 1);
    let mut spec_linear: Vec<NewLinear> = if capture_spec {
        vec![vec![None; n_slots]; t]
    } else {
        Vec::new()
    };
    let mut new_lin: NewLinear = vec![None; n_slots];
    let mut new_mla: Vec<Option<Array>> = vec![None; n_slots];
    let mut new_idx_k: Vec<Option<Array>> = vec![None; n_slots];
    let mut new_idx_pool: Vec<Option<Array>> = vec![None; n_slots];
    let mut share_cache = DsaIndexShareCache::with_mtp_sharing(cfg.index_share_for_mtp_iteration);

    let core_len = cfg.loop_cfg.as_ref().map_or(0, super::loop_core::Glm5LoopConfig::core_len);
    let mut pass1_kv: Vec<Option<Array>> = vec![None; core_len];
    let mut pass1_topk: Vec<Option<Array>> = vec![None; core_len];
    let mut cycle_entry: Option<Array> = None;

    for step in super::loop_core::exec_schedule(g5.layers.len(), cfg.loop_cfg.as_ref()) {
        if stop_slot == Some(step.slot) {
            break;
        }
        if step.is_cycle_start {
            cycle_entry = Some(x_streams.try_slice(2, 0, 1)?.try_reshape(&[b, t, c.hidden_size])?);
        }
        let slot = step.slot;
        let layer = &g5.layers[step.phys_layer];
        // 1. Pre-sublayer mHC stream aggregation + input norm
        let (attn_in, attn_post_c) = match &layer.attn_mhc {
            Some(mhc) => {
                let (h_pre, h_post, h_res) = mhc.coeffs(&x_streams, mm)?;
                (mhc_pre_mix_mode(&x_streams, &h_pre, fast)?, Some((h_post, h_res)))
            }
            None => (x_streams.try_slice(2, 0, 1)?.try_reshape(&[b, t, c.hidden_size])?, None),
        };
        let h_in = layer.input_norm.forward(&attn_in)?;

        // 2. Hybrid mixer: KDA (linear attention) or DSA (KPool / Two-Bank sparse MLA / full MLA)
        let attn_out = match &layer.mixer {
            Glm5Mixer::Kda(kda) => {
                let prev = cache.as_deref().and_then(|ca| ca.linear_state(slot));
                let feats = super::mix::kda_features(kda, &h_in, mm)?;
                let (gated, st, step_sts) = super::mix::kda_recur(kda, &feats, prev, fast, capture_spec)?;
                let out = crate::nn::adapt::adapt_kda_o_proj(model, step.phys_layer, &kda.o_proj, &gated, mm)?;
                new_lin[slot] = Some(st);
                if let Some(sts) = step_sts {
                    for (st_i, s) in sts.into_iter().enumerate() {
                        spec_linear[st_i][slot] = Some(s);
                    }
                }
                out
            }
            Glm5Mixer::Dsa(dsa) => {
                let h = dc.num_heads;
                let (d_nope, d_r, d_c, d_v) = (dc.qk_nope_head_dim, dc.qk_rope_head_dim, dc.kv_lora_rank, dc.v_head_dim);
                let (q_proj_out, q_resid) = dsa.q_proj.forward_with_resid(&h_in, mm)?;
                let q_raw = q_proj_out
                    .try_reshape(&[b, t, h, d_nope + d_r])?
                    .try_transpose(&[0, 2, 1, 3])?;
                let q_nope = q_raw.try_slice(3, 0, d_nope)?;
                let q_pe = q_raw.try_slice(3, d_nope, d_nope + d_r)?;
                let q_pe = if cfg.mla_nope { q_pe } else { q_pe.try_rope(&cos, &sin, dc.rope_traditional)? };
                let q_abs = mm.matmul(&q_nope, &dsa.w_uk.try_reshape(&[1, h, d_nope, d_c])?)?;
                let q_lat = Array::try_concatenate(&[&q_abs, &q_pe], 3)?;

                let kv_raw = dsa.kv_a.forward_with(&h_in, mm)?;
                let c_kv = dsa.kv_a_norm.forward(&kv_raw.try_slice(2, 0, d_c)?)?.try_reshape(&[b, 1, t, d_c])?;
                let k_pe = kv_raw.try_slice(2, d_c, d_c + d_r)?.try_reshape(&[b, 1, t, d_r])?;
                let k_pe = if cfg.mla_nope { k_pe } else { k_pe.try_rope(&cos, &sin, dc.rope_traditional)? };
                let z_new = Array::try_concatenate(&[&c_kv, &k_pe], 3)?;

                let kv_active = match cache.as_deref() {
                    Some(ca) => {
                        let (active, store) = ca.mla_append(slot, &z_new)?;
                        new_mla[slot] = Some(store);
                        active
                    }
                    None => z_new,
                };

                let o_h = if step.is_pass2 {
                    let j = step.core_idx.ok_or_else(|| Error::Internal("GlmLoop: pass2 missing core_idx".into()))?;
                    let lc = cfg.loop_cfg.as_ref().ok_or_else(|| Error::Internal("GlmLoop: pass2 without loop_cfg".into()))?;
                    let (p1_kv, p1_topk) = super::loop_core::require_pass1_snapshot(
                        pass1_kv[j].as_ref(),
                        pass1_topk[j].as_ref(),
                        slot,
                        j,
                    )?;
                    let swa_w = lc.loop_swa_window;
                    let swa_lo = offset.saturating_sub(swa_w - 1);
                    let kv_p2_active = kv_active.try_slice(2, swa_lo, offset + t)?;
                    let o_lat_f32 = crate::mla::two_bank::dsa_two_bank_sparse_mla(
                        &q_lat,
                        p1_kv,
                        p1_topk,
                        &kv_p2_active,
                        swa_lo,
                        swa_w,
                        d_c,
                        dc.attn_scale,
                        offset,
                    )?;
                    crate::mla::two_bank::up_project_f32_to_dt(&o_lat_f32, &dsa.w_uv, q_lat.dtype())?
                } else {
                    let cached_idx = dsa.share_group.and_then(|gid| share_cache.get(gid).cloned());
                    let (o_lat, used_topk) = match (cached_idx, &dsa.indexer) {
                        (Some(topk_idx), _) => {
                            let o = dsa_sparse_mla(&q_lat, &kv_active, &topk_idx, d_c, dc.attn_scale, offset, true)?;
                            (o, Some(topk_idx))
                        }
                        (None, Some(idx)) => {
                            if idx.kpool == 1
                                && cache.as_deref().is_some_and(|ca| ca.qwen4_idx_pool[slot].is_some())
                            {
                                return Err(Error::Format(format!(
                                    "legacy kpool=1 indexer cache at layer {slot} contains idx_pool (expected pre-rotated idx_k without idx_pool)"
                                )));
                            }
                            let prev_k = cache.as_deref().and_then(|ca| ca.qwen4_idx_k[slot].as_ref());
                            let (ti, k_all, k_pool) = idx.select_with_resid(
                                &h_in,
                                q_resid.as_ref(),
                                prev_k,
                                offset,
                                c.rope_theta,
                                &c.rope_scaling,
                                end,
                                mm,
                            )?;
                            new_idx_k[slot] = Some(k_all);
                            new_idx_pool[slot] = k_pool;
                            if let Some(gid) = dsa.share_group {
                                share_cache.insert(gid, ti.clone());
                            }
                            let o = dsa_sparse_mla(&q_lat, &kv_active, &ti, d_c, dc.attn_scale, offset, true)?;
                            (o, Some(ti))
                        }
                        (None, None) if dsa.share_group.is_some() => {
                            return Err(Error::InvalidArgument(
                                "DSA shared layer executed before its share_group producer populated indices"
                                    .into(),
                            ));
                        }
                        (None, None) if fast => {
                            let mut sparse = None;
                            if let (Some(ca), Some(store)) = (cache.as_deref(), new_mla[slot].as_ref()) {
                                let rotary = crate::mla::dyadic::Rotary { theta: c.rope_theta, scaling: &c.rope_scaling, interleaved: dc.rope_traditional, nope: cfg.mla_nope };
                                sparse = ca.mla_sparse_step(slot, &q_lat, (&kv_active, store), dc.attn_scale, &rotary)?;
                            }
                            (sparse.map_or_else(|| q_lat.try_fast_mla_attention(&kv_active, d_c, dc.attn_scale, offset, true), Ok)?, None)
                        }
                        (None, None) => {
                            (q_lat.try_mla_attention(&kv_active, d_c, dc.attn_scale, offset, true)?, None)
                        }
                    };
                    if step.is_pass1
                        && let Some(j) = step.core_idx
                    {
                        let ti = match used_topk {
                            Some(t_arr) => t_arr,
                            None => super::loop_core::full_prefix_indices(b, t, offset + t, dev)?,
                        };
                        pass1_kv[j] = Some(kv_active);
                        pass1_topk[j] = Some(ti);
                    }
                    mm.matmul(&o_lat, &dsa.w_uv.try_reshape(&[1, h, d_c, d_v])?)?
                };
                let o_flat = o_h.try_transpose(&[0, 2, 1, 3])?.try_reshape(&[b, t, h * d_v])?;
                crate::nn::adapt::adapt_o_proj(model, step.phys_layer, &dsa.o_proj, &o_flat, mm)?
            }
        };

        // 3. Post-attention mHC doubly-stochastic stream update
        x_streams = match attn_post_c {
            Some((h_post, h_res)) => {
                mhc_sinkhorn_post_mix_mode(&x_streams, &attn_out, &h_res, &h_post, cfg.mhc_sinkhorn_iters, fast)?
            }
            None => x_streams.try_binary(&attn_out.try_reshape(&[b, t, 1, c.hidden_size])?, BinaryOp::Add)?,
        };

        // 4. Pre-FFN mHC + MLP/MoE + post-FFN mHC
        let (ffn_in, ffn_post_c) = match &layer.ffn_mhc {
            Some(mhc) => {
                let (h_pre, h_post, h_res) = mhc.coeffs(&x_streams, mm)?;
                (mhc_pre_mix_mode(&x_streams, &h_pre, fast)?, Some((h_post, h_res)))
            }
            None => (x_streams.try_slice(2, 0, 1)?.try_reshape(&[b, t, c.hidden_size])?, None),
        };
        let ffn_out = {
            let _reap_blk = crate::prune::reap_collect::enter_block(step.phys_layer);
            crate::nn::adapt::adapt_ffn_direct(
                model,
                step.phys_layer,
                &layer.mlp,
                &layer.post_attn_norm.forward(&ffn_in)?,
                mm,
            )?
        };
        x_streams = match ffn_post_c {
            Some((h_post, h_res)) => {
                mhc_sinkhorn_post_mix_mode(&x_streams, &ffn_out, &h_res, &h_post, cfg.mhc_sinkhorn_iters, fast)?
            }
            None => x_streams.try_binary(&ffn_out.try_reshape(&[b, t, 1, c.hidden_size])?, BinaryOp::Add)?,
        };

        // 5. Loop cycle exit gate (`loop_region_gate_1_{c}`)
        if let Some(gate_c) = step.exit_gate_cycle {
            let lc = cfg.loop_cfg.as_ref().ok_or_else(|| Error::Internal("GlmLoop: gate without loop_cfg".into()))?;
            let x_in = cycle_entry.take().ok_or_else(|| Error::Internal("GlmLoop: missing cycle entry snapshot".into()))?;
            let h_cur = x_streams.try_slice(2, 0, 1)?.try_reshape(&[b, t, c.hidden_size])?;
            let x_next = super::loop_core::apply_loop_region_gate(
                &x_in,
                &h_cur,
                &g5.loop_gates[gate_c],
                lc.loop_gate_norm_cast_bf16,
            )?;
            x_streams = x_next.try_reshape(&[b, t, 1, c.hidden_size])?;
        }
    }
    if crate::prune::reap_collect::is_active() {
        crate::prune::reap_collect::record_glm5_streams(&x_streams);
    }

    let collapsed = if hc > 1 {
        x_streams.try_mean_axes(&[2], false)?
    } else {
        x_streams.try_reshape(&[b, t, c.hidden_size])?
    };

    if stop_slot.is_some() {
        let streams = (hc > 1).then_some(x_streams);
        return Ok((collapsed, streams));
    }

    if let Some(ca) = cache {
        ca.commit_glm5(new_lin, new_mla, new_idx_k, new_idx_pool, t)?;
        if capture_spec {
            ca.spec_steps = Some(crate::kvcache::KvSpecSteps {
                base_len: offset,
                linear: spec_linear,
                lazy_keep: Vec::new(),
                qwen4_ple_conv: Vec::new(),
                qwen4_prev_tokens: Vec::new(),
                inkling2_conv: Vec::new(),
            });
        }
        if ca.mtp_capture_enabled() {
            if g5.mtp.as_deref().is_some_and(super::mtp::Glm5MtpHead::uses_multi_stream_hnorm) {
                // A per-stream `[H_c, D]` hnorm normalises the raw residual streams itself.
                ca.set_mtp_hidden(x_streams);
            } else {
                // MTP reads the stream mean after the final `output_norm` (`h_nextn`).
                ca.set_mtp_hidden(model.norm.forward(&collapsed)?);
            }
        }
    }

    Ok((collapsed, None))
}
