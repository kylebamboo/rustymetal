//! Exact-tier WSP probes (`LlamaModel::attention_weights_at`, `LlamaModel::mlp_activations_at`).
//!
//! Built strictly from existing Tier-2 (`ExecMode::Exact`) `Array` primitives (`docs/FP_CONTRACT_WSP.md`):
//! forces `MatmulImpl::Exact` and `AttnImpl::Exact`, skips `try_fast_gguf_act` and fused `muse::norm_pair`,
//! and guarantees 0-ULP GPU == CPU independent of `model.exec_mode`.

use super::{check, hook, inv};
use crate::nn::{LlamaModel, Mixer, RmsNorm};
use crate::{Array, AttnImpl, AttnMask, BinaryOp, Dtype, Error, MatmulImpl, Result};

/// Maximum byte budget for a single layer's `[H, Q, T_k]` attention-weight tap (512 MiB).
pub const ATTN_PROBE_MAX_BYTES: usize = 512 * 1024 * 1024;

/// Captured post-softmax attention weights for one attention layer (`[H, Q, T_k]` in model dtype).
#[derive(Clone)]
pub struct AttentionWeightsTap {
    pub layer: usize,
    pub head_dim: usize,
    pub num_kv_heads: usize,
    /// First absolute key position covered by axis 2 of `weights` (`256`-aligned when SWA).
    pub key_offset: usize,
    /// Post-softmax weights `[H, Q, T_k]` in model activation dtype (`+0.0` on masked keys).
    pub weights: Array,
}

/// Captured Exact-tier pre-`o_proj` attention input for one attention layer (`[Q, H * head_dim]`),
/// post-`P @ V`, post-`output_gate` (`o ⊙ σ(gate)` when `a.output_gate == true`), and post-`o_proj`
/// IA³ `scale_input` when attached (`docs/FP_CONTRACT_WSP.md` §2.3).
#[derive(Clone)]
pub struct AttentionOInputTap {
    pub layer: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    /// Pre-`o_proj` activation `[Q, H * head_dim]` in model activation dtype `dt`.
    pub o_input: Array,
}

/// Captured pre-`down` / pre-`down_exps` MLP activation(s) for one decoder layer.
#[derive(Clone)]
pub struct MlpActivationTap {
    pub layer: usize,
    pub kind: MlpActivationKind,
}

/// Architecture-specific pre-`down` / pre-`down_exps` activation payload of [`MlpActivationTap`].
#[derive(Clone)]
pub enum MlpActivationKind {
    /// Dense MLP (`FeedForward::Dense` or Gemma 4 dense): `[Q, I]` post-SwiGLU/GeGLU
    /// (including gate/up adapters and `down_proj` feedforward IA³ `scale_input`).
    Dense { act: Array },
    /// Standard `FeedForward::Moe` (`SparseMoe`): routing `(idx: U32 [Q, K], weights: dt [Q, K])`,
    /// pre-`down` `expert_act: dt [Q, K, I_e]`, optional pre-`shared.down` `shared_act: dt [Q, I_s]`,
    /// and optional per-token shared-expert sigmoid gate `shared_gate: dt [Q, 1]` (`σ(w_gate^T h_t)`).
    Moe {
        idx: Array,
        weights: Array,
        expert_act: Array,
        shared_act: Option<Array>,
        shared_gate: Option<Array>,
    },
    /// Gemma 4 parallel dense + `Gemma4MoeBranch`: `dense_act` pre-`mlp.down`, `idx`/`weights`
    /// routed from post-attention residual `u` (not `h_mlp`), and `expert_act` pre-`down_exps`
    /// (`down_exps_scale` excluded).
    Gemma4Parallel {
        dense_act: Array,
        idx: Array,
        weights: Array,
        expert_act: Array,
    },
}

pub(crate) fn check_probe_supported(model: &LlamaModel) -> Result<()> {
    if model.glm5.as_ref().is_some_and(|g5| g5.config.loop_cfg.is_some()) {
        return Err(Error::Unsupported("attention/MLP probes are not supported on GLM-5 looped models".into()));
    }
    if model.deepseek2.is_some() || model.glm5.is_some() || model.nemotron_h.is_some() {
        if model.steer.is_some() && model.nemotron_h.is_some() {
            return Err(Error::Unsupported(format!("residual steering is not yet supported on {} models", model.nh_label())));
        }
        return model.check_active_adapter();
    }
    model.check_tappable()?;
    if model.llama4.is_some() { return Err(Error::Unsupported("attention/MLP probes are not supported on Llama 4 models".into())); }
    if model.gpt_oss.is_some() { return Err(Error::Unsupported("attention/MLP probes are not supported on gpt-oss models".into())); }
    if model.muse.is_some() { return Err(Error::Unsupported("attention/MLP probes are not supported on Muse models".into())); }
    if let Some(ad) = &model.adapter { ad.check_model(model)?; }
    Ok(())
}

pub(crate) fn validate_positions(pos: &[usize], t: usize, name: &str) -> Result<()> {
    if pos.is_empty() {
        return Err(inv(format!("{name} must be non-empty")));
    }
    let mut prev: Option<usize> = None;
    for &p in pos {
        if p >= t {
            return Err(inv(format!("{name} position {p} out of range for {t} tokens")));
        }
        if let Some(pr) = prev
            && p <= pr
        {
            return Err(inv(format!("{name} must be strictly increasing without duplicates (got {pr} then {p})")));
        }
        prev = Some(p);
    }
    Ok(())
}

/// 256-aligned key rectangle `[key_offset, k_end)` for `query_positions` under sliding `window` (`0` = global).
pub(crate) fn compute_key_window(query_positions: &[usize], window: usize) -> (usize, usize) {
    let p_min = query_positions[0];
    let p_max = query_positions[query_positions.len() - 1];
    let k_end = p_max + 1;
    let key_offset = if window > 0 { p_min.saturating_sub(window - 1) & !255 } else { 0 };
    (key_offset, k_end)
}

pub(crate) fn check_attn_probe_cap(layer: usize, h: usize, q_len: usize, t_k: usize, dt: Dtype) -> Result<()> {
    let bytes = h
        .checked_mul(q_len)
        .and_then(|v| v.checked_mul(t_k))
        .and_then(|v| v.checked_mul(dt.size()));
    if bytes.is_none_or(|b| b > ATTN_PROBE_MAX_BYTES) {
        return Err(inv(format!(
            "attention_weights_at layer {layer}: tensor [H={h}, Q={q_len}, T_k={t_k}] ({dt:?}) exceeds 512 MiB cap ({ATTN_PROBE_MAX_BYTES} bytes)"
        )));
    }
    Ok(())
}

pub(crate) fn check_attn_o_probe_cap(layer: usize, q_len: usize, width: usize, dt: Dtype) -> Result<()> {
    let bytes = q_len
        .checked_mul(width)
        .and_then(|v| v.checked_mul(dt.size()));
    if bytes.is_none_or(|b| b > ATTN_PROBE_MAX_BYTES) {
        return Err(inv(format!(
            "attention_o_inputs_at layer {layer}: tensor [Q={q_len}, W={width}] ({dt:?}) exceeds 512 MiB cap ({ATTN_PROBE_MAX_BYTES} bytes)"
        )));
    }
    Ok(())
}

/// Exact T2 post-softmax attention weights `[H, Q, T_k]` from post-RoPE `q [1, H, T, D]` and
/// `k [1, H_kv, T, D]` (`docs/FP_CONTRACT_WSP.md` §2.1).
#[allow(clippy::too_many_arguments)]
pub(crate) fn exact_attention_weights(
    q: &Array,
    k: &Array,
    head_dim: usize,
    num_kv_heads: usize,
    scale: f32,
    window: usize,
    query_positions: &[usize],
    layer: usize,
) -> Result<AttentionWeightsTap> {
    let (h, t, d) = (q.shape()[1], q.shape()[2], q.shape()[3]);
    let g = h / num_kv_heads;
    let dt = q.dtype();
    let dev = q.device();
    let (key_offset, k_end) = compute_key_window(query_positions, window);
    let t_k = k_end - key_offset;
    let q_len = query_positions.len();
    let p_min = query_positions[0];
    let p_max = query_positions[q_len - 1];

    let q_sub = if p_max - p_min + 1 == q_len {
        q.try_slice(2, p_min, p_max + 1)?
    } else {
        let idx_u32: Vec<u32> = query_positions
            .iter()
            .map(|&p| u32::try_from(p).map_err(|_| inv(format!("query position {p} beyond u32::MAX"))))
            .collect::<Result<_>>()?;
        let idx_arr = Array::from_indices(&idx_u32, &[q_len], dev)?;
        q.try_transpose(&[0, 2, 1, 3])?
            .try_reshape(&[t, h * d])?
            .try_take_rows(&idx_arr)?
            .try_reshape(&[1, q_len, h, d])?
            .try_transpose(&[0, 2, 1, 3])?
    };

    let k_sub = k.try_slice(2, key_offset, k_end)?;
    let q5 = q_sub.try_reshape(&[1, num_kv_heads, g, q_len, d])?;
    let k5 = k_sub.try_reshape(&[1, num_kv_heads, 1, t_k, d])?;
    let sc = Array::scalar(scale, dev)?.try_astype(dt)?;
    let s = q5
        .try_matmul(&k5.try_transpose(&[0, 1, 2, 4, 3])?)?
        .try_binary(&sc, BinaryOp::Mul)?;

    let mut mask_vals = vec![f32::NEG_INFINITY; q_len * t_k];
    for (qi, &p) in query_positions.iter().enumerate() {
        let row = &mut mask_vals[qi * t_k..(qi + 1) * t_k];
        let lo = if window > 0 { p.saturating_sub(window - 1) } else { 0 };
        let start_j = lo.max(key_offset);
        let end_j = (p + 1).min(k_end);
        for j_abs in start_j..end_j {
            row[j_abs - key_offset] = 0.0;
        }
    }
    let mask_dt = Array::from_slice(&mask_vals, &[q_len, t_k], dev)?.try_astype(dt)?;
    let s = s.try_binary(&mask_dt, BinaryOp::Add)?;
    let weights = s.try_softmax(-1)?.try_reshape(&[h, q_len, t_k])?;
    Ok(AttentionWeightsTap { layer, head_dim, num_kv_heads, key_offset, weights })
}

/// Gather leading token axis `[T, ...]` at `pos` into a contiguous `[Q, ...]` buffer so large
/// `[T, ...]` intermediates are not retained across streaming eval flushes.
pub(crate) fn gather_leading_rows(x: &Array, pos: Option<&[usize]>) -> Result<Array> {
    let Some(ps) = pos else {
        return Ok(x.clone());
    };
    let t = x.shape()[0];
    let q_len = ps.len();
    let p_min = ps[0];
    let p_max = ps[q_len - 1];
    if p_max - p_min + 1 == q_len {
        if p_min == 0 && q_len == t {
            return Ok(x.clone());
        }
        return x.try_slice(0, p_min, p_max + 1)?.try_contiguous();
    }
    let tail: Vec<usize> = x.shape()[1..].to_vec();
    let row_elems: usize = tail.iter().product();
    let idx_u32: Vec<u32> = ps
        .iter()
        .map(|&p| u32::try_from(p).map_err(|_| inv(format!("token position {p} beyond u32::MAX"))))
        .collect::<Result<_>>()?;
    let idx_arr = Array::from_indices(&idx_u32, &[q_len], x.device())?;
    let gathered = x.try_reshape(&[t, row_elems])?.try_take_rows(&idx_arr)?;
    let mut out_shape = Vec::with_capacity(1 + tail.len());
    out_shape.push(q_len);
    out_shape.extend_from_slice(&tail);
    gathered.try_reshape(&out_shape)
}

pub(crate) fn push_mlp_tap_arrays<'a>(tap: &'a MlpActivationTap, out: &mut Vec<&'a Array>) {
    match &tap.kind {
        MlpActivationKind::Dense { act } => out.push(act),
        MlpActivationKind::Moe { idx, weights, expert_act, shared_act, shared_gate } => {
            out.push(idx);
            out.push(weights);
            out.push(expert_act);
            if let Some(sh) = shared_act {
                out.push(sh);
            }
            if let Some(sg) = shared_gate {
                out.push(sg);
            }
        }
        MlpActivationKind::Gemma4Parallel { dense_act, idx, weights, expert_act } => {
            out.push(dense_act);
            out.push(idx);
            out.push(weights);
            out.push(expert_act);
        }
    }
}

fn attn_gated_out(q: &Array, k: &Array, v: &Array, gate: Option<&Array>, scale: f32, mask: AttnMask) -> Result<Array> {
    let (t, width) = (q.shape()[2], q.shape()[1] * q.shape()[3]);
    let o = AttnImpl::Exact.attend(q, k, v, scale, mask)?.try_transpose(&[0, 2, 1, 3])?.try_reshape(&[1, t, width])?;
    match gate {
        Some(g) => o.try_binary(&crate::linear::sigmoid_f32(&g.try_astype(Dtype::F32)?)?.try_astype(o.dtype())?, BinaryOp::Mul),
        None => Ok(o),
    }
}

#[allow(clippy::too_many_arguments)]
fn attn_qkv_rope(
    a: &crate::nn::Attention,
    h: &Array,
    c: &crate::nn::Config,
    t: usize,
    cos: &Array,
    sin: &Array,
    q_temp: Option<&Array>,
    lora_qkv: &[Option<&crate::lora::LoraLayer>; 3],
) -> Result<(Array, Array, Array, Option<Array>)> {
    let qkv = crate::lora::adapt_all(a.qkv.forward_with(h, MatmulImpl::Exact)?, h, lora_qkv)?;
    let [yq, yk, yv] = qkv.as_slice() else {
        return Err(Error::Internal("qkv yields three outputs".into()));
    };
    let (yq, gate) = if a.output_gate {
        let qg = yq.try_reshape(&[1, t, c.num_heads, 2 * c.head_dim])?;
        (
            qg.try_slice(-1, 0, c.head_dim)?,
            Some(qg.try_slice(-1, c.head_dim, 2 * c.head_dim)?.try_reshape(&[1, t, c.num_heads * c.head_dim])?),
        )
    } else {
        (yq.clone(), None)
    };
    let heads = |y: &Array, nh: usize, nm: &Option<RmsNorm>| -> Result<Array> {
        let y = y.try_reshape(&[1, t, nh, c.head_dim])?;
        match nm { Some(nm) => nm.forward(&y)?, None => y }.try_transpose(&[0, 2, 1, 3])
    };
    let q = heads(&yq, c.num_heads, &a.q_norm)?.try_rope(cos, sin, false)?;
    let q = match q_temp { Some(ts) => q.try_binary(ts, BinaryOp::Mul)?, None => q };
    let k = heads(yk, c.num_kv_heads, &a.k_norm)?.try_rope(cos, sin, false)?;
    let v = heads(yv, c.num_kv_heads, &None)?;
    Ok((q, k, v, gate))
}

fn gdn_out_input_exact(
    la: &crate::linear::GatedDeltaNet,
    h: &Array,
    lora: &[Option<&crate::lora::LoraLayer>; 5],
    mm: MatmulImpl,
) -> Result<Array> {
    let (cfg, t, dt, dev) = (&la.cfg, h.shape()[1], h.dtype(), h.device());
    let (hk, hv, dk, dv, kk) = (cfg.num_k_heads, cfg.num_v_heads, cfg.k_head_dim, cfg.v_head_dim, cfg.conv_kernel);
    let (nk, nv) = (hk * dk, hv * dv);
    let ys = crate::lora::adapt_all(la.proj.forward_with(h, mm)?, h, &lora[..4])?;
    let [qkv, z, bl, al] = ys.as_slice() else {
        return Err(Error::Internal("linear attention projections yield four outputs".into()));
    };
    let st = la.zero_state(1, dt, dev)?;
    let xp = Array::try_concatenate(&[&st.conv, qkv], 1)?;
    let rows = (0..kk).map(|j| xp.try_slice(1, j, j + t)).collect::<Result<Vec<_>>>()?;
    let u = crate::linear::silu_f32(&crate::linear::conv_of_rows(&rows, &la.conv_taps, dt)?.try_astype(Dtype::F32)?)?.try_astype(dt)?;
    let split = |lo, n, heads, hd| u.try_slice(-1, lo, lo + n)?.try_reshape(&[1, t, heads, hd]);
    let (q, k) = if t == 1 {
        let qk = crate::linear::l2_normalize_f32(&split(0, 2 * nk, 2 * hk, dk)?.try_astype(Dtype::F32)?, 1e-6)?
            .try_binary(&la.qk_scale.on(dev), BinaryOp::Mul)?;
        (qk.try_slice(2, 0, hk)?, qk.try_slice(2, hk, 2 * hk)?)
    } else {
        let q = crate::linear::l2_normalize_f32(&split(0, nk, hk, dk)?.try_astype(Dtype::F32)?, 1e-6)?
            .try_binary(&Array::scalar(reference::ops::rsqrt(dk as f32), dev)?, BinaryOp::Mul)?;
        (q, crate::linear::l2_normalize_f32(&split(nk, nk, hk, dk)?.try_astype(Dtype::F32)?, 1e-6)?)
    };
    let v = split(2 * nk, nv, hv, dv)?.try_astype(Dtype::F32)?;
    let beta = crate::linear::sigmoid_f32(&bl.try_astype(Dtype::F32)?)?.try_astype(dt)?.try_astype(Dtype::F32)?;
    let alpha = la.neg_a
        .try_binary(&crate::linear::softplus_f32(&al.try_astype(Dtype::F32)?.try_binary(&la.dt_bias, BinaryOp::Add)?)?, BinaryOp::Mul)?
        .try_exp()?;
    let (_, y) = Array::try_gated_delta_rule(&q, &k, &v, &alpha, &beta, &st.s)?;
    let o = y.try_astype(dt)?;
    let ones = if la.ones.dtype() == dt { la.ones.clone() } else { Array::scalar(1.0, dev)?.try_astype(dt)?.try_broadcast_to(&[dv])? };
    let n = o.try_rms_norm(&ones, la.eps)?;
    let m = if la.norm_w.dtype() == Dtype::F32 {
        n.try_astype(Dtype::F32)?.try_binary(&la.norm_w, BinaryOp::Mul)?
    } else {
        n.try_binary(&la.norm_w, BinaryOp::Mul)?.try_astype(Dtype::F32)?
    };
    let zf = z.try_reshape(&[1, t, hv, dv])?.try_astype(Dtype::F32)?;
    let gate = if la.sigmoid_gate { crate::linear::sigmoid_f32(&zf)? } else { crate::linear::silu_f32(&zf)? };
    let g = m.try_binary(&gate, BinaryOp::Mul)?.try_astype(dt)?.try_reshape(&[1, t, nv])?;
    crate::lora::scale_input(&g, lora[4])
}

impl LlamaModel {
    /// Cacheless Exact-tier post-softmax attention weights at `layers` for `query_positions`,
    /// returned in `layers` order (`None` at `Mixer::Linear` slots).
    ///
    /// Forces `MatmulImpl::Exact` and `AttnImpl::Exact` independent of `self.exec_mode`, uses
    /// 256-aligned SWA key slicing (`docs/FP_CONTRACT_WSP.md` §2), enforces a 512 MiB per-layer
    /// cap, flushes every `max_layers_per_pass` layers, and exits early after the last tapped
    /// attention layer.
    pub fn attention_weights_at(
        &self,
        tokens: &[u32],
        layers: &[usize],
        query_positions: &[usize],
        max_layers_per_pass: usize,
    ) -> Result<Vec<Option<AttentionWeightsTap>>> {
        check_probe_supported(self)?;
        if tokens.is_empty() {
            return Err(inv("attention_weights_at needs at least one token"));
        }
        if max_layers_per_pass == 0 {
            return Err(inv("max_layers_per_pass must be >= 1"));
        }
        validate_positions(query_positions, tokens.len(), "query_positions")?;
        let n = crate::nn::probes_nh::probe_layer_count(self);
        for &l in layers {
            if l >= n { return Err(inv(format!("layer {l} out of range for model with {n} layers"))); }
        }
        if layers.is_empty() { return Ok(vec![]); }
        if let Some(res) = crate::nn::probes_mla::try_probe_attention_weights(self, tokens, layers, query_positions, max_layers_per_pass) {
            return res;
        }
        if let Some(res) = crate::nn::probes_nh::try_probe_attention_weights(self, tokens, layers, query_positions, max_layers_per_pass) { return res; }
        if let Some(g4) = &self.gemma4 {
            return crate::gemma4::probe_attention_weights(self, g4, tokens, layers, query_positions, max_layers_per_pass);
        }

        let c = &self.config;
        let window = self.swa_window()?;
        let dt = self.activation_dtype();
        let mut tap_mask = vec![false; n];
        let mut stop_at: Option<usize> = None;
        for &l in layers {
            if matches!(self.layers[l].mixer, Mixer::Attention(_)) {
                let (key_offset, k_end) = compute_key_window(query_positions, window as usize);
                check_attn_probe_cap(l, c.num_heads, query_positions.len(), k_end - key_offset, dt)?;
                tap_mask[l] = true;
                stop_at = Some(stop_at.map_or(l, |s| s.max(l)));
            }
        }
        let Some(stop_at) = stop_at else {
            return Ok(vec![None; layers.len()]);
        };

        let t = tokens.len();
        let dev = self.device;
        let rotary = c.hybrid.as_ref().map_or(c.head_dim, |h| h.rotary_dim);
        let (cos, sin) = crate::rope::scaled_tables(0, t, rotary, c.rope_theta, &c.rope_scaling, t as u64, dev)?;
        let scale = 1.0 / (c.head_dim as f32).sqrt();
        let mask = AttnMask::Causal { offset: 0, window };
        let mut x = self.embed.forward(tokens, dev)?.try_reshape(&[1, t, c.hidden_size])?;
        let q_temp = crate::nn::attn_temp_scale_array(c.attn_temp_scale, 0, t, x.dtype(), dev)?;
        check(&self.steer, n, 1)?;

        let mm = MatmulImpl::Exact;
        let add = |a: &Array, b: &Array| a.try_binary(b, BinaryOp::Add);
        let mut captured: Vec<Option<AttentionWeightsTap>> = vec![None; n];
        let mut pending: Vec<usize> = Vec::new();
        let mut since_flush = 0usize;

        for (i, layer) in self.layers.iter().enumerate().take(stop_at + 1) {
            let lora_ad = self.active_adapter();
            let lora = |m: crate::lora::Module| lora_ad.get(i, m);
            use crate::lora::Module as M;
            let h = layer.input_norm.forward(&x)?;
            x = match &layer.mixer {
                Mixer::Linear(la) => {
                    let ads = [M::InProjQkv, M::InProjZ, M::InProjB, M::InProjA, M::OutProj].map(lora);
                    let (y, _) = la.forward_adapted_with(&h, None, &ads, mm)?;
                    let x = add(&x, &y)?;
                    let hm = layer.post_attn_norm.forward(&x)?;
                    let (yd, _) = crate::lora::feed_forward_probed(self, i, layer, &hm, false, false, None)?;
                    add(&x, &yd.ok_or_else(|| Error::Internal("missing FFN output".into()))?)?
                }
                Mixer::Attention(a) => {
                    let (q, k, v, gate) = attn_qkv_rope(a, &h, c, t, &cos, &sin, q_temp.as_ref(), &[lora(M::Q), lora(M::K), lora(M::V)])?;
                    if tap_mask[i] {
                        captured[i] = Some(exact_attention_weights(&q, &k, c.head_dim, c.num_kv_heads, scale, window as usize, query_positions, i)?);
                        pending.push(i);
                    }
                    if i == stop_at {
                        break;
                    }
                    let o = attn_gated_out(&q, &k, &v, gate.as_ref(), scale, mask)?;
                    let yo = crate::lora::linear_adapted(&a.o, &o, lora(M::O), mm)?;
                    let x = add(&x, &yo)?;
                    let hm = layer.post_attn_norm.forward(&x)?;
                    let (yd, _) = crate::lora::feed_forward_probed(self, i, layer, &hm, false, false, None)?;
                    add(&x, &yd.ok_or_else(|| Error::Internal("missing FFN output".into()))?)?
                }
            };
            x = hook(&self.steer, i, x, 0, t)?;
            since_flush += 1;
            if since_flush >= max_layers_per_pass {
                let roots: Vec<&Array> = std::iter::once(&x)
                    .chain(pending.iter().filter_map(|&idx| captured[idx].as_ref().map(|tap| &tap.weights)))
                    .collect();
                crate::eval(&roots)?;
                pending.clear();
                since_flush = 0;
            }
        }
        if !pending.is_empty() {
            let roots: Vec<&Array> = pending.iter().filter_map(|&idx| captured[idx].as_ref().map(|tap| &tap.weights)).collect();
            crate::eval(&roots)?;
        }
        Ok(layers.iter().map(|&l| captured[l].clone()).collect())
    }

    /// Cacheless Exact-tier pre-`o_proj` / pre-`linear_attn.out_proj` mixer inputs at `layers`
    /// (`[Q, H * head_dim]` for `Mixer::Attention`; `[Q, Hv * Dv]` for untiled `Mixer::Linear`),
    /// optionally gathered at `token_positions`. Refuses tiled GGUF `Mixer::Linear` (`out_tiled.is_some()`).
    ///
    /// Forces `MatmulImpl::Exact` and `AttnImpl::Exact` independent of `self.exec_mode`, flushes
    /// every `max_layers_per_pass` layers, and exits early right after capturing `max(layers)`.
    pub fn attention_o_inputs_at(
        &self,
        tokens: &[u32],
        layers: &[usize],
        token_positions: Option<&[usize]>,
        max_layers_per_pass: usize,
    ) -> Result<Vec<Option<AttentionOInputTap>>> {
        check_probe_supported(self)?;
        if tokens.is_empty() {
            return Err(inv("attention_o_inputs_at needs at least one token"));
        }
        if max_layers_per_pass == 0 {
            return Err(inv("max_layers_per_pass must be >= 1"));
        }
        if let Some(pos) = token_positions {
            validate_positions(pos, tokens.len(), "token_positions")?;
        }
        let n = crate::nn::probes_nh::probe_layer_count(self);
        for &l in layers {
            if l >= n { return Err(inv(format!("layer {l} out of range for model with {n} layers"))); }
        }
        if layers.is_empty() { return Ok(vec![]); }
        if let Some(res) = crate::nn::probes_mla::try_probe_attention_o_inputs(self, tokens, layers, token_positions, max_layers_per_pass) {
            return res;
        }
        if let Some(res) = crate::nn::probes_nh::try_probe_attention_o_inputs(self, tokens, layers, token_positions, max_layers_per_pass) { return res; }
        if let Some(g4) = &self.gemma4 {
            return crate::gemma4::probe_attention_o_inputs(
                self, g4, tokens, layers, token_positions, max_layers_per_pass,
            );
        }

        let c = &self.config;
        let q_len = token_positions.map_or(tokens.len(), <[usize]>::len);
        let dt = self.activation_dtype();
        let width = c.num_heads * c.head_dim;
        let mut tap_mask = vec![false; n];
        let mut stop_at: Option<usize> = None;
        for &l in layers {
            match &self.layers[l].mixer {
                Mixer::Attention(_) => {
                    check_attn_o_probe_cap(l, q_len, width, dt)?;
                    tap_mask[l] = true;
                    stop_at = Some(stop_at.map_or(l, |s| s.max(l)));
                }
                Mixer::Linear(la) => {
                    if la.out_tiled.is_some() {
                        return Err(Error::Unsupported(format!(
                            "wsp: linear_attn.out_proj on tiled GGUF layout (layer {l}) is unsupported; requires untiled HF column order"
                        )));
                    }
                    check_attn_o_probe_cap(l, q_len, la.cfg.num_v_heads * la.cfg.v_head_dim, dt)?;
                    tap_mask[l] = true;
                    stop_at = Some(stop_at.map_or(l, |s| s.max(l)));
                }
            }
        }
        let Some(stop_at) = stop_at else {
            return Ok(vec![None; layers.len()]);
        };

        let t = tokens.len();
        let dev = self.device;
        let rotary = c.hybrid.as_ref().map_or(c.head_dim, |h| h.rotary_dim);
        let (cos, sin) = crate::rope::scaled_tables(0, t, rotary, c.rope_theta, &c.rope_scaling, t as u64, dev)?;
        let (scale, mask) = (1.0 / (c.head_dim as f32).sqrt(), AttnMask::Causal { offset: 0, window: self.swa_window()? });
        let mut x = self.embed.forward(tokens, dev)?.try_reshape(&[1, t, c.hidden_size])?;
        let q_temp = crate::nn::attn_temp_scale_array(c.attn_temp_scale, 0, t, x.dtype(), dev)?;
        check(&self.steer, n, 1)?;

        let mm = MatmulImpl::Exact;
        let add = |a: &Array, b: &Array| a.try_binary(b, BinaryOp::Add);
        let mut captured: Vec<Option<AttentionOInputTap>> = vec![None; n];
        let mut pending: Vec<usize> = Vec::new();
        let mut since_flush = 0usize;

        for (i, layer) in self.layers.iter().enumerate().take(stop_at + 1) {
            let lora_ad = self.active_adapter();
            let lora = |m: crate::lora::Module| lora_ad.get(i, m);
            use crate::lora::Module as M;
            let h = layer.input_norm.forward(&x)?;
            x = match &layer.mixer {
                Mixer::Linear(la) => {
                    let ads = [M::InProjQkv, M::InProjZ, M::InProjB, M::InProjA, M::OutProj].map(lora);
                    let y = if tap_mask[i] {
                        let g_in = gdn_out_input_exact(la, &h, &ads, mm)?;
                        let nv = la.cfg.num_v_heads * la.cfg.v_head_dim;
                        let o_input = gather_leading_rows(&g_in.try_reshape(&[t, nv])?, token_positions)?;
                        captured[i] = Some(AttentionOInputTap {
                            layer: i,
                            num_heads: la.cfg.num_v_heads,
                            head_dim: la.cfg.v_head_dim,
                            o_input,
                        });
                        pending.push(i);
                        if i == stop_at {
                            break;
                        }
                        match ads[4] {
                            Some(l) => {
                                let yo = la.out.forward_with(&g_in, mm)?;
                                l.apply(&g_in.try_astype(Dtype::F32)?, &yo)?
                            }
                            None => la.out.forward_with(&g_in, mm)?,
                        }
                    } else {
                        la.forward_adapted_with(&h, None, &ads, mm)?.0
                    };
                    let x = add(&x, &y)?;
                    let hm = layer.post_attn_norm.forward(&x)?;
                    let (yd, _) = crate::lora::feed_forward_probed(self, i, layer, &hm, false, false, None)?;
                    add(&x, &yd.ok_or_else(|| Error::Internal("missing FFN output".into()))?)?
                }
                Mixer::Attention(a) => {
                    let (q, k, v, gate) = attn_qkv_rope(a, &h, c, t, &cos, &sin, q_temp.as_ref(), &[lora(M::Q), lora(M::K), lora(M::V)])?;
                    let o = attn_gated_out(&q, &k, &v, gate.as_ref(), scale, mask)?;
                    let o_l = lora(M::O);
                    let o_in = crate::lora::scale_input(&o, o_l)?;
                    if tap_mask[i] {
                        let o_input = gather_leading_rows(&o_in.try_reshape(&[t, width])?, token_positions)?;
                        captured[i] = Some(AttentionOInputTap { layer: i, num_heads: c.num_heads, head_dim: c.head_dim, o_input });
                        pending.push(i);
                    }
                    if i == stop_at {
                        break;
                    }
                    let yo = match o_l {
                        Some(l) => { let y = a.o.forward_with(&o_in, mm)?; l.apply(&o_in.try_astype(Dtype::F32)?, &y)? }
                        None => a.o.forward_with(&o_in, mm)?,
                    };
                    let x = add(&x, &yo)?;
                    let hm = layer.post_attn_norm.forward(&x)?;
                    let (yd, _) = crate::lora::feed_forward_probed(self, i, layer, &hm, false, false, None)?;
                    add(&x, &yd.ok_or_else(|| Error::Internal("missing FFN output".into()))?)?
                }
            };
            x = hook(&self.steer, i, x, 0, t)?;
            since_flush += 1;
            if since_flush >= max_layers_per_pass {
                let roots: Vec<&Array> = std::iter::once(&x)
                    .chain(pending.iter().filter_map(|&idx| captured[idx].as_ref().map(|tap| &tap.o_input)))
                    .collect();
                crate::eval(&roots)?;
                pending.clear();
                since_flush = 0;
            }
        }
        if !pending.is_empty() {
            let roots: Vec<&Array> = pending.iter().filter_map(|&idx| captured[idx].as_ref().map(|tap| &tap.o_input)).collect();
            crate::eval(&roots)?;
        }
        Ok(layers.iter().map(|&l| captured[l].clone()).collect())
    }

    /// Cacheless Exact-tier pre-`down` / pre-`down_exps` MLP activations at `layers` (returned in
    /// `layers` order), optionally gathered at `token_positions`.
    ///
    /// Forces `MatmulImpl::Exact` and `AttnImpl::Exact` independent of `self.exec_mode`, skips
    /// `try_fast_gguf_act` and fused `muse::norm_pair`, flushes every `max_layers_per_pass`
    /// layers, and exits early right after capturing `max(layers)`.
    pub fn mlp_activations_at(
        &self,
        tokens: &[u32],
        layers: &[usize],
        token_positions: Option<&[usize]>,
        max_layers_per_pass: usize,
    ) -> Result<Vec<MlpActivationTap>> {
        check_probe_supported(self)?;
        if tokens.is_empty() {
            return Err(inv("mlp_activations_at needs at least one token"));
        }
        if max_layers_per_pass == 0 {
            return Err(inv("max_layers_per_pass must be >= 1"));
        }
        if let Some(pos) = token_positions {
            validate_positions(pos, tokens.len(), "token_positions")?;
        }
        let n = crate::nn::probes_nh::probe_layer_count(self);
        let mut tap_mask = vec![false; n];
        let mut stop_at = 0usize;
        for &l in layers {
            if l >= n { return Err(inv(format!("layer {l} out of range for model with {n} layers"))); }
            tap_mask[l] = true;
            stop_at = stop_at.max(l);
        }
        if layers.is_empty() { return Ok(vec![]); }
        if let Some(res) = crate::nn::probes_mla::try_probe_mlp_activations(self, tokens, layers, token_positions, max_layers_per_pass) {
            return res;
        }
        if let Some(res) = crate::nn::probes_nh::try_probe_mlp_activations(self, tokens, layers, token_positions, max_layers_per_pass) { return res; }
        if let Some(g4) = &self.gemma4 {
            return crate::gemma4::probe_mlp_activations(self, g4, tokens, layers, token_positions, max_layers_per_pass);
        }

        let c = &self.config;
        let t = tokens.len();
        let dev = self.device;
        let rotary = c.hybrid.as_ref().map_or(c.head_dim, |h| h.rotary_dim);
        let (cos, sin) = crate::rope::scaled_tables(0, t, rotary, c.rope_theta, &c.rope_scaling, t as u64, dev)?;
        let (scale, mask) = (1.0 / (c.head_dim as f32).sqrt(), AttnMask::Causal { offset: 0, window: self.swa_window()? });
        let mut x = self.embed.forward(tokens, dev)?.try_reshape(&[1, t, c.hidden_size])?;
        let q_temp = crate::nn::attn_temp_scale_array(c.attn_temp_scale, 0, t, x.dtype(), dev)?;
        check(&self.steer, n, 1)?;

        let mm = MatmulImpl::Exact;
        let add = |a: &Array, b: &Array| a.try_binary(b, BinaryOp::Add);
        let mut captured: Vec<Option<MlpActivationTap>> = vec![None; n];
        let mut pending: Vec<usize> = Vec::new();
        let mut since_flush = 0usize;

        for (i, layer) in self.layers.iter().enumerate().take(stop_at + 1) {
            let lora_ad = self.active_adapter();
            let lora = |m: crate::lora::Module| lora_ad.get(i, m);
            use crate::lora::Module as M;
            let h = layer.input_norm.forward(&x)?;
            let x_mid = match &layer.mixer {
                Mixer::Linear(la) => {
                    let ads = [M::InProjQkv, M::InProjZ, M::InProjB, M::InProjA, M::OutProj].map(lora);
                    let (y, _) = la.forward_adapted_with(&h, None, &ads, mm)?;
                    add(&x, &y)?
                }
                Mixer::Attention(a) => {
                    let (q, k, v, gate) = attn_qkv_rope(a, &h, c, t, &cos, &sin, q_temp.as_ref(), &[lora(M::Q), lora(M::K), lora(M::V)])?;
                    let o = attn_gated_out(&q, &k, &v, gate.as_ref(), scale, mask)?;
                    let yo = crate::lora::linear_adapted(&a.o, &o, lora(M::O), mm)?;
                    add(&x, &yo)?
                }
            };
            let hm = layer.post_attn_norm.forward(&x_mid)?;
            let stop_here = i == stop_at;
            let (yd, tap) = crate::lora::feed_forward_probed(self, i, layer, &hm, tap_mask[i], stop_here, token_positions)?;
            if let Some(t_cap) = tap {
                captured[i] = Some(t_cap);
                pending.push(i);
            }
            if stop_here {
                break;
            }
            let yd = yd.ok_or_else(|| Error::Internal("missing FFN output".into()))?;
            x = hook(&self.steer, i, add(&x_mid, &yd)?, 0, t)?;
            since_flush += 1;
            if since_flush >= max_layers_per_pass {
                let mut roots: Vec<&Array> = Vec::with_capacity(1 + pending.len() * 4);
                roots.push(&x);
                for &idx in &pending {
                    if let Some(tap) = &captured[idx] {
                        push_mlp_tap_arrays(tap, &mut roots);
                    }
                }
                crate::eval(&roots)?;
                pending.clear();
                since_flush = 0;
            }
        }
        if !pending.is_empty() {
            let mut roots: Vec<&Array> = Vec::with_capacity(pending.len() * 4);
            for &idx in &pending {
                if let Some(tap) = &captured[idx] {
                    push_mlp_tap_arrays(tap, &mut roots);
                }
            }
            crate::eval(&roots)?;
        }
        layers
            .iter()
            .map(|&l| captured[l].clone().ok_or_else(|| Error::Internal(format!("missing tapped MLP layer {l}"))))
            .collect()
    }
}
