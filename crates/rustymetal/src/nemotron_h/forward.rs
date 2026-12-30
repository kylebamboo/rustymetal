//! The Nemotron-H / LFM2 decoder forward (`x = x + mixer(norm(x))` per block).

use super::{NemotronHExtra, NhMixer};
use crate::array::Array;
use crate::kvcache::KvCache;
use crate::nn::{Attention, LlamaModel, RmsNorm};
use crate::{BinaryOp, Error, Result};

/// RoPE tables (`cos`, `sin`) of one call.
type Rope = (Array, Array);

/// Cacheless forward environment shared by [`crate::checkpoint::hidden_nemotron_h`] and
/// `extent` `0..L_start` prefix-cache splits (`docs/FP_CONTRACT_EXTENT.md`).
#[derive(Clone)]
pub(crate) struct NhUncachedEnv {
    pub b: usize,
    pub t: usize,
    pub dt: crate::Dtype,
    pub rope: Option<Rope>,
}

/// Prepare initial residual `x` (`[b, t, D]`) and [`NhUncachedEnv`] for cacheless Nemotron-H / LFM2 execution.
pub(crate) fn prepare_uncached_env(
    model: &LlamaModel,
    nh: &NemotronHExtra,
    tokens: &[u32],
    b: usize,
) -> Result<(Array, NhUncachedEnv)> {
    if model.active_adapter().is_some() {
        return Err(Error::Unsupported(format!(
            "LoRA adapters are not yet supported on {} models",
            nh.config.label()
        )));
    }
    if model.steer.is_some() {
        return Err(Error::Unsupported(format!(
            "residual steering is not yet supported on {} models",
            nh.config.label()
        )));
    }
    let c = &model.config;
    let (t, dev) = (tokens.len() / b, model.device);
    let mut x = model.embed.forward(tokens, dev)?.try_reshape(&[b, t, c.hidden_size])?;
    if nh.config.lfm2.is_some() {
        x = x.try_astype(crate::Dtype::F32)?;
    }
    let dt = x.dtype();
    let rope = match &nh.config.lfm2 {
        Some(_) => Some(crate::rope::scaled_tables(
            0,
            t,
            c.head_dim,
            c.rope_theta,
            &crate::rope::Scaling::None,
            t as u64,
            dev,
        )?),
        None => None,
    };
    Ok((x, NhUncachedEnv { b, t, dt, rope }))
}

/// Run one cacheless Nemotron-H / LFM2 block `i` under `Exact` attention/matmul (zero recurrent state).
pub(crate) fn run_uncached_block(
    model: &LlamaModel,
    nh: &NemotronHExtra,
    env: &NhUncachedEnv,
    x: &Array,
    i: usize,
) -> Result<Array> {
    let c = &model.config;
    let blk = &nh.layers[i];
    let mm = model.effective_matmul();
    let h = blk.norm.forward(x)?;
    let out = match &blk.mixer {
        NhMixer::Mamba(m) => m.forward(&h, None, mm)?.0,
        NhMixer::Attention(a) => attention(model, a, i, &h, None, env.rope.as_ref())?.0,
        NhMixer::Mlp { up, down } => {
            let a = super::relu_sq(&up.forward_with(&h, mm)?)?;
            down.forward_with(&a, mm)?
        }
        NhMixer::Conv(m) => m.forward(&h, None, mm)?.0,
        NhMixer::Ffn(f) => {
            let _reap_blk = crate::prune::reap_collect::enter_block(if nh.config.lfm2.is_some() {
                i / 2
            } else {
                i
            });
            f.forward_with(&h.try_reshape(&[env.b * env.t, c.hidden_size])?, mm)?
                .try_reshape(&[env.b, env.t, c.hidden_size])?
        }
        NhMixer::Moe(m) => {
            let _reap_blk = crate::prune::reap_collect::enter_block(i);
            m.forward(&h.try_reshape(&[env.b * env.t, c.hidden_size])?, mm)?
                .try_reshape(&[env.b, env.t, c.hidden_size])?
        }
    };
    x.try_binary(&out.try_astype(env.dt)?, BinaryOp::Add)
}

/// Grouped-query attention of block `i` on the normed input `h` `[B, T, D]`: NoPE on Nemotron-H; on LFM2 the
/// per-head q / k RMSNorm then RoPE (`rope`) before the cache.
fn attention(model: &LlamaModel, a: &Attention, i: usize, h: &Array, cache: Option<&KvCache>, rope: Option<&Rope>) -> Result<(Array, Option<crate::kvcache::KvLayer>)> {
    let c = &model.config;
    let (b, t) = (h.shape()[0], h.shape()[1]);
    let mm = model.effective_matmul();
    let qkv = a.qkv.forward_with(h, mm)?;
    let [yq, yk, yv] = qkv.as_slice() else { return Err(Error::Internal(format!("{} qkv yields three outputs", model.nemotron_h.as_ref().map_or("", |nh| nh.config.label())))) };
    let heads = |y: &Array, n: usize, norm: &Option<RmsNorm>, rotate: bool| -> Result<Array> {
        let y = y.try_reshape(&[b, t, n, c.head_dim])?;
        let y = match norm {
            Some(nm) => nm.forward(&y)?,
            None => y,
        };
        let y = y.try_transpose(&[0, 2, 1, 3])?;
        match rope {
            Some((cos, sin)) if rotate => y.try_rope(cos, sin, false),
            _ => Ok(y),
        }
    };
    let (q, k, v) = (heads(yq, c.num_heads, &a.q_norm, true)?, heads(yk, c.num_kv_heads, &a.k_norm, true)?, heads(yv, c.num_kv_heads, &None, false)?);
    let scale = 1.0 / (c.head_dim as f32).sqrt();
    let (o, kv) = match cache {
        None => (crate::AttnImpl::Exact.attend(&q, &k, &v, scale, crate::AttnMask::Causal { offset: 0, window: 0 })?, None),
        Some(ca) => {
            let (o, kv) = ca.attend_window_mode(i, &q, &k, &v, scale, 0, model.attn_impl, model.exec_mode == crate::ExecMode::Fast)?;
            (o, Some(kv))
        }
    };
    let o = o.try_transpose(&[0, 2, 1, 3])?.try_reshape(&[b, t, c.num_heads * c.head_dim])?;
    Ok((a.o.forward_with(&o, mm)?, kv))
}

/// Nemotron-H hidden forward returning the pre-final-norm rows `[b * T, hidden_size]`.
pub(crate) fn forward_hidden(model: &LlamaModel, nh: &NemotronHExtra, tokens: &[u32], b: usize, cache: Option<&mut KvCache>, _rope_len: Option<u64>) -> Result<Array> {
    if let Some(ca) = cache.as_deref()
        && ca.poisoned
    {
        return Err(Error::Unsupported("this KV cache was left inconsistent by a failed forward whose rollback also failed: start a new cache".into()));
    }
    if model.active_adapter().is_some() {
        return Err(Error::Unsupported(format!("LoRA adapters are not yet supported on {} models", nh.config.label())));
    }
    if model.steer.is_some() {
        return Err(Error::Unsupported(format!("residual steering is not yet supported on {} models", nh.config.label())));
    }
    let c = &model.config;
    let (n, t, dev) = (nh.layers.len(), tokens.len() / b, model.device);
    let mm = model.effective_matmul();
    let mut x = model.embed.forward(tokens, dev)?.try_reshape(&[b, t, c.hidden_size])?;
    // LFM2: the residual stream is f32 whatever the embedding's dtype (a float embedding would keep f16 / bf16)
    if nh.config.lfm2.is_some() {
        x = x.try_astype(crate::Dtype::F32)?;
    }
    let dt = x.dtype();
    let rope = match &nh.config.lfm2 {
        Some(_) => {
            let offset = u32::try_from(cache.as_deref().map_or(0, |ca| ca.len())).map_err(|_| Error::Unsupported("context beyond 2^32 tokens".into()))?;
            Some(crate::rope::scaled_tables(offset, t, c.head_dim, c.rope_theta, &crate::rope::Scaling::None, u64::from(offset) + t as u64, dev)?)
        }
        None => None,
    };
    let rows = b * t;
    let can_fast_add_norm = model.exec_mode == crate::ExecMode::Fast
        && dev == crate::Device::Gpu
        && rows <= crate::array::FAST_NORM_PAIR_MAX_ROWS
        && crate::eval::fast_norm::fast_fusion_caps().1;
    let mut new_kv = Vec::with_capacity(n);
    let mut new_lin = Vec::with_capacity(n);
    let mut next_h: Option<Array> = None;
    for (i, blk) in nh.layers.iter().enumerate() {
        let h = match next_h.take() {
            Some(h_pre) => h_pre,
            None => blk.norm.forward(&x)?,
        };
        let (out, kv, lin) = match &blk.mixer {
            NhMixer::Mamba(m) => {
                let prev = cache.as_deref().and_then(|ca| ca.linear_state(i));
                let (y, st) = m.forward(&h, prev, mm)?;
                (y, None, Some(st))
            }
            NhMixer::Attention(a) => {
                let (y, kv) = attention(model, a, i, &h, cache.as_deref(), rope.as_ref())?;
                (y, kv, None)
            }
            NhMixer::Mlp { up, down } => {
                let a = super::relu_sq(&up.forward_with(&h, mm)?)?;
                (down.forward_with(&a, mm)?, None, None)
            }
            NhMixer::Conv(m) => {
                let prev = cache.as_deref().and_then(|ca| ca.linear_state(i));
                let (y, st) = m.forward(&h, prev, mm)?;
                (y, None, Some(st))
            }
            NhMixer::Ffn(f) => {
                let _reap_blk = crate::prune::reap_collect::enter_block(if nh.config.lfm2.is_some() { i / 2 } else { i });
                (f.forward_with(&h.try_reshape(&[b * t, c.hidden_size])?, mm)?.try_reshape(&[b, t, c.hidden_size])?, None, None)
            }
            NhMixer::Moe(m) => {
                let _reap_blk = crate::prune::reap_collect::enter_block(i);
                (m.forward(&h.try_reshape(&[b * t, c.hidden_size])?, mm)?.try_reshape(&[b, t, c.hidden_size])?, None, None)
            }
        };
        if can_fast_add_norm
            && out.dtype() == dt
            && let Some(nblk) = nh.layers.get(i + 1)
            && nblk.norm.weight.shape() == [c.hidden_size]
            && (nblk.norm.weight.dtype() == dt || nblk.norm.weight.dtype() == crate::Dtype::F32)
            && nblk.norm.weight.device() == x.device()
        {
            let (s, nh_h) = x.try_fast_add_rms_norm(&out, &nblk.norm.weight, nblk.norm.eps)?;
            x = s;
            next_h = Some(nh_h);
        } else {
            x = x.try_binary(&out.try_astype(dt)?, BinaryOp::Add)?;
        }
        // A multi-token call evaluates block by block: a lazy graph over all blocks would keep every
        // block's intermediates (about 0.4 of `[t, 2 * inner + ..]` f32 each) alive until its end.
        // Never materialize mid-graph during reverse-mode tracing (`docs/FP_CONTRACT_EXTENT.md`).
        if t > 1 && !crate::nn::extent_forward::is_grad_tracing() {
            let mut roots = vec![&x];
            if let Some(ref nh_h) = next_h {
                roots.push(nh_h);
            }
            roots.extend(lin.iter().flat_map(|s| [&s.conv, &s.s]));
            if let Some((k, v)) = &kv {
                k.push_arrays(&mut roots);
                v.push_arrays(&mut roots);
            }
            crate::eval(&roots)?;
        }
        new_kv.push(kv);
        new_lin.push(lin);
    }
    if let Some(ca) = cache {
        ca.commit(new_kv, new_lin, t);
    }
    x.try_reshape(&[b * t, c.hidden_size])
}

impl NhMixer {
    /// `(heads, head_dim)` of a Mamba2 or ShortConv `out_proj` (`None` on other mixers).
    pub(crate) fn linear_out_geometry(&self) -> Option<(usize, usize)> {
        match self {
            NhMixer::Mamba(m) => Some((m.cfg.heads, m.cfg.head_dim)),
            NhMixer::Conv(c) => Some((1, c.dim())),
            _ => None,
        }
    }

    /// Borrow `out_proj` of a Mamba2 or ShortConv mixer (`None` on other mixers).
    pub(crate) fn linear_out_proj(&self) -> Option<&crate::nn::Linear> {
        match self {
            NhMixer::Mamba(m) => Some(&m.out_proj),
            NhMixer::Conv(c) => Some(&c.out_proj),
            _ => None,
        }
    }

    /// Mutably borrow `out_proj` of a Mamba2 or ShortConv mixer (`None` on other mixers).
    pub(crate) fn linear_out_proj_mut(&mut self) -> Option<&mut crate::nn::Linear> {
        match self {
            NhMixer::Mamba(m) => Some(&mut m.out_proj),
            NhMixer::Conv(c) => Some(&mut c.out_proj),
            _ => None,
        }
    }

    /// Cacheless Exact-tier pre-`out_proj` activation `[1, T, W]` plus `(heads, head_dim)` for
    /// `Mamba` and `Conv` mixers (`Ok(None)` on other mixers).
    pub(crate) fn out_input_exact(&self, h: &Array) -> Result<Option<(Array, usize, usize)>> {
        match self {
            NhMixer::Mamba(m) => Ok(Some((m.out_input_exact(h)?, m.cfg.heads, m.cfg.head_dim))),
            NhMixer::Conv(c) => Ok(Some((c.out_input_exact(h)?, 1, c.dim()))),
            _ => Ok(None),
        }
    }

    /// Cacheless forward of a `Mamba` or `Conv` mixer under `mm` (`Ok(None)` on other mixers).
    pub(crate) fn forward_recurrent_cacheless(&self, h: &Array, mm: crate::MatmulImpl) -> Result<Option<Array>> {
        match self {
            NhMixer::Mamba(m) => Ok(Some(m.forward(h, None, mm)?.0)),
            NhMixer::Conv(c) => Ok(Some(c.forward(h, None, mm)?.0)),
            _ => Ok(None),
        }
    }

    /// Visit `in_proj` and `out_proj` of a `Mamba` or `Conv` mixer for quant parameter accounting.
    pub(crate) fn visit_recurrent_linears<'a>(&'a self, on_lin: &mut dyn FnMut(&'a crate::nn::Linear)) {
        match self {
            NhMixer::Mamba(m) => {
                on_lin(&m.in_proj);
                on_lin(&m.out_proj);
            }
            NhMixer::Conv(c) => {
                on_lin(&c.in_proj);
                on_lin(&c.out_proj);
            }
            _ => {}
        }
    }
}

impl NemotronHExtra {
    /// Cacheless Exact-tier `(q, k, v)` for `NhMixer::Attention` (`NoPE` on Nemotron-H; per-head
    /// q/k RMSNorm + full-head NEOX RoPE on LFM2; `v` unrotated).
    pub(crate) fn attention_qkv_exact(
        c: &crate::nn::Config,
        a: &Attention,
        h: &Array,
        rope: Option<&Rope>,
        mm: crate::MatmulImpl,
        label: &str,
    ) -> Result<(Array, Array, Array)> {
        let (b, t) = (h.shape()[0], h.shape()[1]);
        let qkv = a.qkv.forward_with(h, mm)?;
        let [yq, yk, yv] = qkv.as_slice() else {
            return Err(Error::Internal(format!("{label} qkv yields three outputs")));
        };
        let heads = |y: &Array, n: usize, norm: &Option<RmsNorm>, rotate: bool| -> Result<Array> {
            let y = y.try_reshape(&[b, t, n, c.head_dim])?;
            let y = match norm {
                Some(nm) => nm.forward(&y)?,
                None => y,
            };
            let y = y.try_transpose(&[0, 2, 1, 3])?;
            match rope {
                Some((cos, sin)) if rotate => y.try_rope(cos, sin, false),
                _ => Ok(y),
            }
        };
        Ok((
            heads(yq, c.num_heads, &a.q_norm, true)?,
            heads(yk, c.num_kv_heads, &a.k_norm, true)?,
            heads(yv, c.num_kv_heads, &None, false)?,
        ))
    }

    /// Initialize cacheless NH/LFM2 probe stream `(x [1, T, D], dt, optional LFM2 RoPE)`.
    pub(crate) fn init_probe_stream(
        &self,
        model: &LlamaModel,
        tokens: &[u32],
    ) -> Result<(Array, crate::Dtype, Option<Rope>)> {
        if model.active_adapter().is_some() {
            return Err(Error::Unsupported(format!(
                "LoRA adapters are not yet supported on {} models",
                self.config.label()
            )));
        }
        if model.steer.is_some() {
            return Err(Error::Unsupported(format!(
                "residual steering is not yet supported on {} models",
                self.config.label()
            )));
        }
        let (c, t, dev) = (&model.config, tokens.len(), model.device);
        let mut x = model.embed.forward(tokens, dev)?.try_reshape(&[1, t, c.hidden_size])?;
        if self.config.lfm2.is_some() {
            x = x.try_astype(crate::Dtype::F32)?;
        }
        let dt = x.dtype();
        let rope = match &self.config.lfm2 {
            Some(_) => Some(crate::rope::scaled_tables(
                0, t, c.head_dim, c.rope_theta, &crate::rope::Scaling::None, t as u64, dev,
            )?),
            None => None,
        };
        Ok((x, dt, rope))
    }

    /// Run one cacheless NH/LFM2 prefix mixer under `mm` (zero recurrent state, Exact attention).
    pub(crate) fn run_prefix_mixer(
        &self,
        c: &crate::nn::Config,
        mixer: &NhMixer,
        h: &Array,
        t: usize,
        rope: Option<&Rope>,
        mm: crate::MatmulImpl,
    ) -> Result<Array> {
        match mixer {
            NhMixer::Mamba(_) | NhMixer::Conv(_) => mixer
                .forward_recurrent_cacheless(h, mm)?
                .ok_or_else(|| Error::Internal("missing recurrent output".into())),
            NhMixer::Attention(a) => {
                let (q, k, v) = Self::attention_qkv_exact(c, a, h, rope, mm, self.config.label())?;
                let scale = 1.0 / (c.head_dim as f32).sqrt();
                let o = crate::AttnImpl::Exact
                    .attend(&q, &k, &v, scale, crate::AttnMask::Causal { offset: 0, window: 0 })?
                    .try_transpose(&[0, 2, 1, 3])?
                    .try_reshape(&[1, t, c.num_heads * c.head_dim])?;
                a.o.forward_with(&o, mm)
            }
            NhMixer::Mlp { up, down } => {
                let a = super::relu_sq(&up.forward_with(h, mm)?)?;
                down.forward_with(&a, mm)
            }
            NhMixer::Moe(m) => {
                m.forward(&h.try_reshape(&[t, c.hidden_size])?, mm)?.try_reshape(&[1, t, c.hidden_size])
            }
            NhMixer::Ffn(f) => f
                .forward_with(&h.try_reshape(&[t, c.hidden_size])?, mm)?
                .try_reshape(&[1, t, c.hidden_size]),
        }
    }

    /// Exact-tier `NhMoe` pre-down capture returning `(idx, weights, expert_act, shared_act, out)`.
    pub(crate) fn moe_probed_exact(
        m: &super::NhMoe,
        h: &Array,
        t: usize,
        hidden: usize,
        stop_here: bool,
    ) -> Result<(Array, Array, Array, Array, Option<Array>)> {
        let mm = crate::MatmulImpl::Exact;
        let h2 = h.try_reshape(&[t, hidden])?;
        let dt = h2.dtype();
        let logits = m.router.forward_with(&h2, mm)?;
        let cfg = crate::moe::V3RoutingConfig {
            sigmoid_routing: true,
            routed_scaling_factor: m.scale,
            n_group: 1,
            topk_group: 1,
        };
        let (idx, w) = crate::moe::route_v3(&logits, m.top_k, m.norm_topk_prob, &cfg, Some(&m.exp_probs_b), dt)?;
        let inp = match &m.latent {
            Some((down, _)) => down.forward_with(&h2, mm)?,
            None => h2.clone(),
        };
        let width = inp.shape()[1];
        let hb = inp.try_reshape(&[t, 1, width])?.try_broadcast_to(&[t, m.top_k, width])?;
        let a = super::relu_sq(&m.up.forward_with(&hb, &idx, mm)?)?;
        let sh_act = super::relu_sq(&m.shared_up.forward_with(&h2, mm)?)?;
        if stop_here {
            return Ok((idx, w, a, sh_act, None));
        }
        let y = m.down.forward_with(&a, &idx, mm)?;
        let mut routed = crate::moe::combine(&w, &y)?;
        if let Some((_, up)) = &m.latent {
            routed = up.forward_with(&routed, mm)?;
        }
        let shared = m.shared_down.forward_with(&sh_act, mm)?;
        let out = routed.try_binary(&shared, BinaryOp::Add)?.try_reshape(&[1, t, hidden])?;
        Ok((idx, w, a, sh_act, Some(out)))
    }

    /// Push all editable float spine `Array`s of `self` into `arrays` for `ModelFingerprint`.
    pub(crate) fn push_wsp_fingerprint_arrays<'a>(&'a self, arrays: &mut Vec<&'a Array>) {
        use crate::moe::Experts;
        use crate::nn::{FeedForward, Linear};
        for blk in &self.layers {
            match &blk.mixer {
                NhMixer::Attention(a) => {
                    if let Linear::Dense { w, .. } = &a.o { arrays.push(w); }
                }
                NhMixer::Mamba(_) | NhMixer::Conv(_) => {
                    if let Some(Linear::Dense { w, .. }) = blk.mixer.linear_out_proj() { arrays.push(w); }
                }
                NhMixer::Mlp { down: Linear::Dense { w, .. }, .. } => arrays.push(w),
                NhMixer::Moe(m) => {
                    if let Linear::Dense { w, .. } = &m.shared_down { arrays.push(w); }
                }
                NhMixer::Ffn(FeedForward::Dense(mlp)) => {
                    if let Linear::Dense { w, .. } = &mlp.down { arrays.push(w); }
                }
                NhMixer::Ffn(FeedForward::Moe(m)) => {
                    if let Experts::Dense { w } = &m.down { arrays.push(w); }
                    if let Some(sh) = &m.shared && let Linear::Dense { w, .. } = &sh.mlp.down {
                        arrays.push(w);
                    }
                }
                _ => {}
            }
        }
    }

    /// Collect every quantizable `Linear`, `Projections`, and `Experts` reference in `self`.
    pub(crate) fn collect_quant_weights<'a>(
        &'a self,
        lins: &mut Vec<&'a crate::nn::Linear>,
        projs: &mut Vec<&'a crate::nn::Projections>,
        exps: &mut Vec<&'a crate::moe::Experts>,
    ) {
        use crate::nn::FeedForward;
        for blk in &self.layers {
            match &blk.mixer {
                NhMixer::Attention(a) => { projs.push(&a.qkv); lins.push(&a.o); }
                NhMixer::Mamba(_) | NhMixer::Conv(_) => blk.mixer.visit_recurrent_linears(&mut |l| lins.push(l)),
                NhMixer::Mlp { up, down } => { lins.push(up); lins.push(down); }
                NhMixer::Moe(m) => {
                    lins.push(&m.router);
                    lins.push(&m.shared_up);
                    lins.push(&m.shared_down);
                    if let Some((ld, lu)) = &m.latent { lins.push(ld); lins.push(lu); }
                    exps.push(&m.up);
                    exps.push(&m.down);
                }
                NhMixer::Ffn(FeedForward::Dense(m)) => { projs.push(&m.gate_up); lins.push(&m.down); }
                NhMixer::Ffn(FeedForward::Moe(m)) => {
                    lins.push(&m.router);
                    exps.push(&m.gate);
                    exps.push(&m.up);
                    exps.push(&m.down);
                    if let Some(sh) = &m.shared {
                        projs.push(&sh.mlp.gate_up);
                        lins.push(&sh.mlp.down);
                        if let Some(g) = &sh.gate { lins.push(g); }
                    }
                }
            }
        }
    }

    /// Scoped mapped-weight detachment for Nemotron-H / LFM2 spine targets only. Never detaches
    /// Nemotron-H routed `NhMixer::Moe.down` or frozen SSM/conv/norm/router/latent weights.
    pub(crate) fn detach_mapped_float_wsp_targets_for(
        &mut self,
        layers: Option<&[usize]>,
        attn: bool,
        moe: bool,
    ) -> Result<usize> {
        use crate::moe::Experts;
        use crate::nn::{FeedForward, Linear};
        use std::sync::Arc;
        #[derive(Clone, Copy)]
        enum Slot {
            AttnO(usize), LinearOut(usize), MlpDown(usize), MoeShared(usize),
            FfnDense(usize), FfnMoe(usize), FfnShared(usize),
        }
        if !attn && !moe { return Ok(0); }
        let layer_ok = |l: usize| layers.is_none_or(|ls| ls.contains(&l));
        let mut staged: Vec<(Slot, Array)> = Vec::new();
        let mut consider = |slot: Slot, w: &Array| -> Result<()> {
            if !w.dtype().is_float() { return Ok(()); }
            if w.ref_count() != 1 {
                return Err(Error::Unsupported(format!(
                    "WSP detach refused: target weight Array is shared externally (ref_count = {}, expected 1)",
                    w.ref_count()
                )));
            }
            if w.is_immutable_weight() || w.offset() != 0 || w.storage().is_none_or(|s| Arc::strong_count(&s) > 2) {
                staged.push((slot, w.try_copy()?));
            }
            Ok(())
        };
        for (i, blk) in self.layers.iter().enumerate() {
            if !layer_ok(i) { continue; }
            match &blk.mixer {
                NhMixer::Attention(a) if attn => if let Linear::Dense { w, .. } = &a.o { consider(Slot::AttnO(i), w)?; },
                NhMixer::Mamba(_) | NhMixer::Conv(_) if attn => if let Some(Linear::Dense { w, .. }) = blk.mixer.linear_out_proj() { consider(Slot::LinearOut(i), w)?; },
                NhMixer::Mlp { down: Linear::Dense { w, .. }, .. } if moe => consider(Slot::MlpDown(i), w)?,
                NhMixer::Moe(m) if moe => if let Linear::Dense { w, .. } = &m.shared_down { consider(Slot::MoeShared(i), w)?; },
                NhMixer::Ffn(FeedForward::Dense(mlp)) if moe => if let Linear::Dense { w, .. } = &mlp.down { consider(Slot::FfnDense(i), w)?; },
                NhMixer::Ffn(FeedForward::Moe(m)) if moe => {
                    if let Experts::Dense { w } = &m.down { consider(Slot::FfnMoe(i), w)?; }
                    if let Some(sh) = &m.shared && let Linear::Dense { w, .. } = &sh.mlp.down {
                        consider(Slot::FfnShared(i), w)?;
                    }
                }
                _ => {}
            }
        }
        if staged.is_empty() { return Ok(0); }
        let refs: Vec<&Array> = staged.iter().map(|(_, cp)| cp).collect();
        crate::eval(&refs)?;
        let count = staged.len();
        for (slot, cp) in staged {
            match slot {
                Slot::AttnO(i) => if let NhMixer::Attention(a) = &mut self.layers[i].mixer && let Linear::Dense { w, .. } = &mut a.o { *w = cp; },
                Slot::LinearOut(i) => if let Some(Linear::Dense { w, .. }) = self.layers[i].mixer.linear_out_proj_mut() { *w = cp; },
                Slot::MlpDown(i) => if let NhMixer::Mlp { down: Linear::Dense { w, .. }, .. } = &mut self.layers[i].mixer { *w = cp; },
                Slot::MoeShared(i) => if let NhMixer::Moe(m) = &mut self.layers[i].mixer && let Linear::Dense { w, .. } = &mut m.shared_down { *w = cp; },
                Slot::FfnDense(i) => if let NhMixer::Ffn(FeedForward::Dense(mlp)) = &mut self.layers[i].mixer && let Linear::Dense { w, .. } = &mut mlp.down { *w = cp; },
                Slot::FfnMoe(i) => if let NhMixer::Ffn(FeedForward::Moe(m)) = &mut self.layers[i].mixer && let Experts::Dense { w } = &mut m.down { *w = cp; },
                Slot::FfnShared(i) => if let NhMixer::Ffn(FeedForward::Moe(m)) = &mut self.layers[i].mixer && let Some(sh) = &mut m.shared && let Linear::Dense { w, .. } = &mut sh.mlp.down { *w = cp; },
            }
        }
        Ok(count)
    }
}
