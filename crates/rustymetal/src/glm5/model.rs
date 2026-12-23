//! End-to-end GLM-5.3 / `Glm5Next` / `GlmMoeDsa` hybrid decoder model:
//! - 3:1 KDA (Kimi Delta Attention) + DSA (Dynamic Sparse MLA with `index_kpool=4`) layers
//! - 4-stream Manifold-Constrained Hyper-Connections (mHC, 20-iter Sinkhorn-Knopp)
//! - Hybrid `KvCache` reusing `linear` (KDA recurrent state), `mla_kv` (compressed latent KV),
//!   and `qwen4_idx_k` / `qwen4_idx_pool` (indexer key caches), with full atomic checkpointing.

use super::{DsaIndexShareCache, dsa_sparse_mla, mhc_pre_mix_mode, mhc_sinkhorn_post_mix_mode};
use crate::deepseek2::{DeepSeek2Config, MlaQueryProj};
use crate::kvcache::{KvCache, NewLinear};
use crate::linear::LinearState;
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
}

impl Glm5Config {
    /// Default 3:1 KDA:DSA layer schedule (every 4th layer starting at index 3 is DSA).
    pub fn default_schedule(num_layers: usize, full_attn_interval: usize) -> Vec<Glm5LayerKind> {
        let interval = full_attn_interval.max(1);
        (0..num_layers)
            .map(|i| if (i + 1) % interval == 0 { Glm5LayerKind::Dsa } else { Glm5LayerKind::Kda })
            .collect()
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

/// Extra state carried by [`LlamaModel::glm5`].
pub struct Glm5Extra {
    pub config: Glm5Config,
    pub layers: Vec<Glm5Layer>,
    /// Optional `Glm5Next` Multi-Token Prediction head (`blk.{L..L+N}.nextn`).
    pub mtp: Option<Box<super::mtp::Glm5MtpHead>>,
}

impl Glm5Extra {
    /// Whether any main or MTP DSA indexer layer uses `kpool == 1` (pre-normalized, pre-rotated
    /// `idx_k` cache representation without `idx_pool`).
    pub(crate) fn has_kpool1_indexer(&self) -> bool {
        let main_k1 = self.layers.iter().any(|l| {
            matches!(&l.mixer, Glm5Mixer::Dsa(d) if d.indexer.as_ref().is_some_and(|i| i.kpool == 1))
        });
        let mtp_k1 = self.mtp.as_deref().is_some_and(|h| {
            h.blocks.iter().any(|b| b.dsa.indexer.as_ref().is_some_and(|i| i.kpool == 1))
        });
        main_k1 || mtp_k1
    }

    /// Validate a hydrated MLA latent cache array `[B >= 1, 1, cap >= len, kv_lora_rank + qk_rope_head_dim]`
    /// before indexing its dimensions, returning `Ok(Some(B))` when present or `Ok(None)` when absent.
    fn validate_hydrated_mla_store(
        &self,
        mla: Option<&Array>,
        len: usize,
        where_label: &str,
    ) -> Result<Option<usize>> {
        let Some(a) = mla else {
            return Ok(None);
        };
        let latent_dim = self.config.mla.kv_lora_rank + self.config.mla.qk_rope_head_dim;
        let &[b, heads, cap, dim] = a.shape() else {
            return Err(Error::Format(format!(
                "{where_label} has malformed MLA latent shape {:?} (expected 4-D [B, 1, cap >= {len}, {latent_dim}])",
                a.shape()
            )));
        };
        if b == 0 || heads != 1 || cap < len || dim != latent_dim {
            return Err(Error::Format(format!(
                "{where_label} has incompatible MLA latent shape {:?} (expected [B >= 1, 1, cap >= {len}, {latent_dim}])",
                a.shape()
            )));
        }
        Ok(Some(b))
    }

    /// Reject legacy/incompatible hydrated `kpool == 1` indexer caches (which populated `idx_pool`
    /// alongside raw `idx_k`, omitted `idx_k` on a populated producer, or have wrong dtype/batch/dims).
    pub(crate) fn validate_hydrated_idx_cache(&self, cache: &KvCache) -> Result<()> {
        let mut seen_groups: Vec<usize> = Vec::new();
        for (i, layer) in self.layers.iter().enumerate() {
            if let Glm5Mixer::Dsa(d) = &layer.mixer {
                let is_producer = match d.share_group {
                    Some(gid) if seen_groups.contains(&gid) => false,
                    Some(gid) => {
                        if d.indexer.is_some() {
                            seen_groups.push(gid);
                        }
                        d.indexer.is_some()
                    }
                    None => d.indexer.is_some(),
                };
                if let Some(idx) = &d.indexer
                    && idx.kpool == 1
                {
                    if cache.qwen4_idx_pool.get(i).and_then(Option::as_ref).is_some() {
                        return Err(Error::Format(format!(
                            "legacy kpool=1 indexer cache at layer {i} contains idx_pool (expected pre-rotated idx_k without idx_pool)"
                        )));
                    }
                    let mla_batch = self.validate_hydrated_mla_store(
                        cache.mla_kv.get(i).and_then(Option::as_ref),
                        cache.len(),
                        &format!("kpool=1 indexer cache at layer {i}"),
                    )?;
                    let ik_opt = cache.qwen4_idx_k.get(i).and_then(Option::as_ref);
                    if !cache.is_empty() && is_producer && mla_batch.is_some() && ik_opt.is_none() {
                        return Err(Error::Format(format!(
                            "kpool=1 indexer cache at layer {i} is missing idx_k for populated latent cache (len={})",
                            cache.len()
                        )));
                    }
                    if let Some(ik) = ik_opt {
                        if ik.dtype() != Dtype::F32 {
                            return Err(Error::Format(format!(
                                "kpool=1 indexer cache at layer {i} has idx_k dtype {:?} (expected F32)",
                                ik.dtype()
                            )));
                        }
                        if ik.ndim() != 3 || ik.shape()[1] < cache.len() || ik.shape()[2] != idx.head_dim {
                            return Err(Error::Format(format!(
                                "kpool=1 indexer cache at layer {i} has incompatible idx_k shape {:?} for len {} and head_dim {}",
                                ik.shape(),
                                cache.len(),
                                idx.head_dim
                            )));
                        }
                        if let Some(b) = mla_batch
                            && ik.shape()[0] != b
                        {
                            return Err(Error::Format(format!(
                                "kpool=1 indexer cache at layer {i} has idx_k batch {} != latent batch {b}",
                                ik.shape()[0]
                            )));
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Reject legacy/incompatible hydrated `kpool == 1` MTP indexer states.
    pub(crate) fn validate_hydrated_mtp_state(&self, st: &super::mtp::Glm5MtpState) -> Result<()> {
        let Some(head) = self.mtp.as_deref() else {
            return Ok(());
        };
        for (m, blk) in head.blocks.iter().enumerate() {
            if let Some(idx) = &blk.dsa.indexer
                && idx.kpool == 1
            {
                if st.idx_pool.get(m).and_then(Option::as_ref).is_some() {
                    return Err(Error::Format(format!(
                        "legacy kpool=1 MTP indexer cache at block {m} contains idx_pool (expected pre-rotated idx_k without idx_pool)"
                    )));
                }
                let mlen = st.meta.lens.get(m).copied().unwrap_or(0);
                let mla_batch = self.validate_hydrated_mla_store(
                    st.mla_kv.get(m).and_then(Option::as_ref),
                    mlen,
                    &format!("kpool=1 MTP indexer cache at block {m}"),
                )?;
                let ik_opt = st.idx_k.get(m).and_then(Option::as_ref);
                if mlen > 0 && mla_batch.is_some() && ik_opt.is_none() {
                    return Err(Error::Format(format!(
                        "kpool=1 MTP indexer cache at block {m} is missing idx_k for populated latent cache (len={mlen})"
                    )));
                }
                if let Some(ik) = ik_opt {
                    if ik.dtype() != Dtype::F32 {
                        return Err(Error::Format(format!(
                            "kpool=1 MTP indexer cache at block {m} has idx_k dtype {:?} (expected F32)",
                            ik.dtype()
                        )));
                    }
                    if ik.ndim() != 3 || ik.shape()[1] < mlen || ik.shape()[2] != idx.head_dim {
                        return Err(Error::Format(format!(
                            "kpool=1 MTP indexer cache at block {m} has incompatible idx_k shape {:?} for len {mlen} and head_dim {}",
                            ik.shape(),
                            idx.head_dim
                        )));
                    }
                    if let Some(b) = mla_batch
                        && ik.shape()[0] != b
                    {
                        return Err(Error::Format(format!(
                            "kpool=1 MTP indexer cache at block {m} has idx_k batch {} != latent batch {b}",
                            ik.shape()[0]
                        )));
                    }
                }
            }
        }
        Ok(())
    }
}

impl Glm5KdaBlock {
    fn forward_with_spec(
        &self,
        h_in: &Array,
        prev_state: Option<&LinearState>,
        mm: crate::MatmulImpl,
        fast: bool,
        capture_spec: bool,
    ) -> Result<(Array, LinearState, Option<Vec<LinearState>>)> {
        super::mix::kda_forward_with_spec(self, h_in, prev_state, mm, fast, capture_spec)
    }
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
    pub(crate) fn commit_glm5(
        &mut self,
        linear: NewLinear,
        mla_kv: Vec<Option<Array>>,
        idx_k: Vec<Option<Array>>,
        idx_pool: Vec<Option<Array>>,
        t: usize,
    ) {
        self.linear = linear;
        self.mla_kv = mla_kv;
        self.qwen4_idx_k = idx_k;
        self.qwen4_idx_pool = idx_pool;
        self.spec_steps = None;
        self.len += t;
    }
}

/// Forward pass of a `Glm5Next` / `GlmMoeDsa` hybrid decoder (`[b * T, hidden_size]`).
pub(crate) fn forward_hidden(
    model: &LlamaModel,
    g5: &Glm5Extra,
    tokens: &[u32],
    b: usize,
    cache: Option<&mut KvCache>,
    rope_len: Option<u64>,
) -> Result<Array> {
    if let Some(ca) = cache.as_deref()
        && ca.poisoned
    {
        return Err(Error::Unsupported("glm5 forward: KV cache is poisoned".into()));
    }
    let c = &model.config;
    let cfg = &g5.config;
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

    let mm = model.effective_matmul();
    let fast = model.exec_mode == crate::ExecMode::Fast;
    let n_layers = g5.layers.len();
    let capture_spec = cache.as_deref().is_some_and(|ca| ca.capture_spec_steps && t > 1);
    let mut spec_linear: Vec<NewLinear> = if capture_spec {
        vec![vec![None; n_layers]; t]
    } else {
        Vec::new()
    };
    let mut new_lin: NewLinear = vec![None; n_layers];
    let mut new_mla: Vec<Option<Array>> = vec![None; n_layers];
    let mut new_idx_k: Vec<Option<Array>> = vec![None; n_layers];
    let mut new_idx_pool: Vec<Option<Array>> = vec![None; n_layers];
    let mut share_cache = DsaIndexShareCache::with_mtp_sharing(cfg.index_share_for_mtp_iteration);

    for (i, layer) in g5.layers.iter().enumerate() {
        // 1. Pre-sublayer mHC stream aggregation + input norm
        let (attn_in, attn_post_c) = match &layer.attn_mhc {
            Some(mhc) => {
                let (h_pre, h_post, h_res) = mhc.coeffs(&x_streams, mm)?;
                (mhc_pre_mix_mode(&x_streams, &h_pre, fast)?, Some((h_post, h_res)))
            }
            None => (x_streams.try_slice(2, 0, 1)?.try_reshape(&[b, t, c.hidden_size])?, None),
        };
        let h_in = layer.input_norm.forward(&attn_in)?;

        // 2. Hybrid mixer: KDA (linear attention) or DSA (KPool sparse MLA / full MLA)
        let attn_out = match &layer.mixer {
            Glm5Mixer::Kda(kda) => {
                let prev = cache.as_deref().and_then(|ca| ca.linear_state(i));
                let (out, st, step_sts) = kda.forward_with_spec(&h_in, prev, mm, fast, capture_spec)?;
                new_lin[i] = Some(st);
                if let Some(sts) = step_sts {
                    for (step, s) in sts.into_iter().enumerate() {
                        spec_linear[step][i] = Some(s);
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
                        let (active, store) = ca.mla_append(i, &z_new)?;
                        new_mla[i] = Some(store);
                        active
                    }
                    None => z_new,
                };

                let cached_idx = dsa.share_group.and_then(|gid| share_cache.get(gid).cloned());
                let o_lat = match (cached_idx, &dsa.indexer) {
                    (Some(topk_idx), _) => {
                        dsa_sparse_mla(&q_lat, &kv_active, &topk_idx, d_c, dc.attn_scale, offset, true)?
                    }
                    (None, Some(idx)) => {
                        if idx.kpool == 1
                            && cache.as_deref().is_some_and(|ca| ca.qwen4_idx_pool[i].is_some())
                        {
                            return Err(Error::Format(format!(
                                "legacy kpool=1 indexer cache at layer {i} contains idx_pool (expected pre-rotated idx_k without idx_pool)"
                            )));
                        }
                        let prev_k = cache.as_deref().and_then(|ca| ca.qwen4_idx_k[i].as_ref());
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
                        new_idx_k[i] = Some(k_all);
                        new_idx_pool[i] = k_pool;
                        if let Some(gid) = dsa.share_group {
                            share_cache.insert(gid, ti.clone());
                        }
                        dsa_sparse_mla(&q_lat, &kv_active, &ti, d_c, dc.attn_scale, offset, true)?
                    }
                    (None, None) if dsa.share_group.is_some() => {
                        return Err(Error::InvalidArgument(
                            "DSA shared layer executed before its share_group producer populated indices"
                                .into(),
                        ));
                    }
                    (None, None) if fast => {
                        q_lat.try_fast_mla_attention(&kv_active, d_c, dc.attn_scale, offset, true)?
                    }
                    (None, None) => q_lat.try_mla_attention(&kv_active, d_c, dc.attn_scale, offset, true)?,
                };
                let o_h = mm.matmul(&o_lat, &dsa.w_uv.try_reshape(&[1, h, d_c, d_v])?)?;
                let o_flat = o_h.try_transpose(&[0, 2, 1, 3])?.try_reshape(&[b, t, h * d_v])?;
                dsa.o_proj.forward_with(&o_flat, mm)?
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
            let _reap_blk = crate::prune::reap_collect::enter_block(i);
            layer.mlp.forward_with(&layer.post_attn_norm.forward(&ffn_in)?, mm)?
        };
        x_streams = match ffn_post_c {
            Some((h_post, h_res)) => {
                mhc_sinkhorn_post_mix_mode(&x_streams, &ffn_out, &h_res, &h_post, cfg.mhc_sinkhorn_iters, fast)?
            }
            None => x_streams.try_binary(&ffn_out.try_reshape(&[b, t, 1, c.hidden_size])?, BinaryOp::Add)?,
        };
    }
    if crate::prune::reap_collect::is_active() {
        crate::prune::reap_collect::record_glm5_streams(&x_streams);
    }

    let collapsed = if hc > 1 {
        x_streams.try_mean_axes(&[2], false)?
    } else {
        x_streams.try_reshape(&[b, t, c.hidden_size])?
    };

    if let Some(ca) = cache {
        ca.commit_glm5(new_lin, new_mla, new_idx_k, new_idx_pool, t);
        if capture_spec {
            ca.spec_steps = Some(crate::kvcache::KvSpecSteps {
                base_len: offset,
                linear: spec_linear,
                lazy_keep: Vec::new(),
                qwen4_ple_conv: Vec::new(),
                qwen4_prev_tokens: Vec::new(),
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

    collapsed.try_reshape(&[b * t, c.hidden_size])
}
