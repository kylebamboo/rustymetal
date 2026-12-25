//! gpt-oss (`general.architecture = "gpt-oss"`, OpenAI gpt-oss-20b / -120b) decoder forward,
//! mirroring the GGUF reference's `llm_build_openai_moe`:
//!
//! - attention: biased q/k/v/o projections, NEOX RoPE (YaRN from `rope.scaling.*`), scale
//!   `1/sqrt(head_dim)`, a learned per-head sink logit `s_h` (`blk.N.attn_sinks.weight`) joining
//!   every softmax with a zero value row, and sliding-window (`attention.sliding_window`, 128)
//!   attention on even layers / full causal attention on odd layers;
//! - MoE FFN: biased router, top-k on the raw logits, softmax over the k selected logits
//!   (`SOFTMAX_WEIGHT` gating), biased gate/up/down experts, and the clamped `swiglu_oai`
//!   activation `(min(g, L) * sigmoid(alpha * min(g, L))) * (clamp(u, -L, L) + 1)`.
//!
//! The sink is carried by `Prim::RelSinkAttention`'s zero-sink softmax: with a constant
//! relative table `-s_h`, `softmax([0, x_i - s_h]) == softmax([s_h, x_i])` on the key columns.

use crate::kvcache::KvCache;
use crate::moe::{Experts, combine};
use crate::nn::{FeedForward, LlamaModel, Mixer};
use crate::{Array, BinaryOp, Dtype, Error, MatmulImpl, Result};

/// `swiglu_oai` alpha (the GGUF reference's `LLM_FFN_SWIGLU_OAI_MOE`, `1.702f`).
pub const SWIGLU_OAI_ALPHA: f32 = 1.702;
/// `swiglu_oai` clamp limit (`7.0f`).
pub const SWIGLU_OAI_LIMIT: f32 = 7.0;

/// gpt-oss hyper-parameters beyond [`crate::nn::Config`].
#[derive(Clone, Debug, PartialEq)]
pub struct GptOssConfig {
    /// Keys visible to a sliding-window layer (the query's own position included).
    pub sliding_window: usize,
    /// Layer `i` is a sliding-window layer (`i % 2 == 0` in the GGUF reference).
    pub is_swa: Vec<bool>,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub expert_intermediate_size: usize,
}

/// Per-layer tensors beyond [`crate::nn::Block`] (whose `mlp` is a [`crate::moe::SparseMoe`]
/// holding the router with its bias and the three expert stacks).
#[derive(Clone)]
pub struct GptOssLayerExtra {
    /// `blk.N.attn_sinks.weight` (`F32 [H]`).
    pub sinks: Array,
    /// `blk.N.ffn_{gate,up,down}_exps.bias` (`[E, F]`, `[E, F]`, `[E, D]`), in the activation dtype.
    pub gate_bias: Array,
    pub up_bias: Array,
    pub down_bias: Array,
}

/// gpt-oss configuration and per-layer tensors on [`LlamaModel`].
#[derive(Clone)]
pub struct GptOssExtra {
    pub config: GptOssConfig,
    pub layers: Vec<GptOssLayerExtra>,
}

/// `R_dt(swiglu_oai(f32(gate), f32(up)))`: `x = min(g, L)`, `y = max(min(u, L), -L)`,
/// `(x / (1 + exp(-(alpha * x)))) * (y + 1)` (the GGUF reference's `ggml_swiglu_oai` op order).
pub fn swiglu_oai(gate: &Array, up: &Array, alpha: f32, limit: f32) -> Result<Array> {
    let dt = gate.dtype();
    let dev = gate.device();
    let s = |v: f32| Array::scalar(v, dev);
    let x = gate.try_astype(Dtype::F32)?.try_binary(&s(limit)?, BinaryOp::Minimum)?;
    let y = up.try_astype(Dtype::F32)?.try_binary(&s(limit)?, BinaryOp::Minimum)?.try_binary(&s(-limit)?, BinaryOp::Maximum)?;
    let e = s(alpha)?.try_binary(&x, BinaryOp::Mul)?.try_neg()?.try_exp()?;
    let glu = x.try_binary(&s(1.0)?.try_binary(&e, BinaryOp::Add)?, BinaryOp::Div)?;
    glu.try_binary(&y.try_binary(&s(1.0)?, BinaryOp::Add)?, BinaryOp::Mul)?.try_astype(dt)
}

/// gpt-oss routing over `logits` (`[T, E]`): `top_k` of the f32 logits (indices in ascending
/// order) and the softmax over the selected logits, rounded to `dt`.
pub fn route_softmax_selected(logits: &Array, top_k: usize, dt: Dtype) -> Result<(Array, Array)> {
    let l32 = logits.try_astype(Dtype::F32)?;
    let idx = l32.try_top_k(top_k)?;
    let w = l32.try_gather_last(&idx)?.try_softmax(-1)?.try_astype(dt)?;
    Ok((idx, w))
}

/// `y [T, k, N] + bias[idx]` with `bias [E, N]`.
pub(crate) fn add_expert_bias(y: &Array, bias: &Array, idx: &Array) -> Result<Array> {
    let &[t, k, n] = y.shape() else {
        return Err(Error::Internal(format!("expert output {:?} is not [T, k, N]", y.shape())));
    };
    let b = bias.try_take_rows(&idx.try_reshape(&[t * k])?)?.try_reshape(&[t, k, n])?;
    y.try_binary(&b.try_astype(y.dtype())?, BinaryOp::Add)
}

/// The expert stacks of a gpt-oss layer (tests, diagnostics).
pub fn layer_experts(model: &LlamaModel, layer: usize) -> Option<[&Experts; 3]> {
    match &model.layers.get(layer)?.mlp {
        FeedForward::Moe(m) => Some([&m.gate, &m.up, &m.down]),
        FeedForward::Dense(_) => None,
    }
}

/// Environment shared by the gpt-oss forward loop, adapted runner, and activation-checkpoint replay.
#[derive(Clone)]
pub(crate) struct GptOssEnv {
    pub b: usize,
    pub t: usize,
    pub offset: usize,
    pub need: usize,
    pub off32: u32,
    pub swa_w: u32,
    pub end: usize,
    pub cos: Array,
    pub sin: Array,
    pub dt: Dtype,
}

/// Validate gpt-oss cache/layer invariants, embed `tokens`, and build [`GptOssEnv`].
pub(crate) fn prepare_env(
    model: &LlamaModel,
    go: &GptOssExtra,
    tokens: &[u32],
    b: usize,
    cache: Option<&KvCache>,
    rope_len: Option<u64>,
) -> Result<(Array, GptOssEnv)> {
    if let Some(ca) = cache {
        if ca.config().window.is_some() || ca.config().quant.is_some() {
            return Err(Error::Unsupported("gpt-oss sink attention does not support --kv-window or --kv-quant cache overrides".into()));
        }
        if ca.poisoned {
            return Err(Error::Unsupported("this KV cache was left inconsistent by a failed forward whose rollback also failed: start a new cache".into()));
        }
    }
    let c = &model.config;
    let (n, t, dev) = (model.layers.len(), tokens.len() / b, model.device);
    if go.layers.len() != n || go.config.is_swa.len() != n {
        return Err(Error::Internal("gpt-oss extra layer count mismatch".into()));
    }
    let offset = cache.map_or(0, KvCache::len);
    let need = offset + t;
    let off32 = u32::try_from(offset).map_err(|_| Error::Unsupported("context beyond 2^32 tokens".into()))?;
    let swa_w = u32::try_from(go.config.sliding_window).map_err(|_| Error::Unsupported("sliding_window beyond 2^32".into()))?;
    let end = rope_len.unwrap_or(need as u64);
    let (cos, sin) = crate::rope::scaled_tables(off32, t, c.head_dim, c.rope_theta, &c.rope_scaling, end, dev)?;
    let x = model.embed.forward(tokens, dev)?.try_reshape(&[b, t, c.hidden_size])?;
    let dt = x.dtype();
    let env = GptOssEnv {
        b,
        t,
        offset,
        need,
        off32,
        swa_w,
        end: end as usize,
        cos,
        sin,
        dt,
    };
    Ok((x, env))
}

/// Run offloaded gpt-oss MoE experts via `moe_store` (keeps `checkpoint` free of M5->M2 edges).
pub(crate) fn run_offloaded_moe(
    h_off: &crate::moe_store::OffloadedExpert,
    hb: &Array,
    idx: &Array,
    ex: &GptOssLayerExtra,
    mm: MatmulImpl,
) -> Result<Array> {
    crate::moe_store::dispatch_arch::run_gpt_oss_moe(
        h_off,
        hb,
        idx,
        &ex.gate_bias,
        &ex.up_bias,
        &ex.down_bias,
        mm,
    )
}

/// Commit accumulated gpt-oss KV planes to `cache` (keeps `checkpoint` free of M5->M2 edges).
pub(crate) fn commit_kv(cache: &mut KvCache, new_kv: Vec<Option<(crate::kvcache::KvPlane, crate::kvcache::KvPlane)>>, n: usize, t: usize) {
    cache.commit(new_kv, vec![None; n], t);
}

/// Opaque KV-write accumulator for [`attend_layer`].
pub(crate) type GptOssKvBuf = Vec<Option<(crate::kvcache::KvPlane, crate::kvcache::KvPlane)>>;

/// Sink-attention core for one gpt-oss layer (`yq`, `yk`, `yv` -> `[b, t, h * hd]`).
/// Strictly lowers through VJP-backed `Prim::RelSinkAttention` whenever `!allow_fast`,
/// `grad::is_tracing()`, or `ExecMode::Exact`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn attend_layer(
    model: &LlamaModel,
    go: &GptOssExtra,
    env: &GptOssEnv,
    i: usize,
    yq: &Array,
    yk: &Array,
    yv: &Array,
    cache: Option<&KvCache>,
    new_kv: &mut GptOssKvBuf,
    allow_fast: bool,
) -> Result<Array> {
    let c = &model.config;
    let ex = &go.layers[i];
    let (b, t, h, hkv, hd) = (env.b, env.t, c.num_heads, c.num_kv_heads, c.head_dim);
    let tracing = crate::grad::is_tracing();
    // Decode (t <= 4) takes split-K rel-sink kernel and t >= 16 takes prefill T1 fast sink kernel
    // in Fast inference; tracing, Exact mode, and checkpoint replay always keep VJP-backed Prim::RelSinkAttention.
    let fast_attn = allow_fast && !tracing && model.exec_mode == crate::ExecMode::Fast && (t >= 16 || t <= 4);
    let q = yq.try_reshape(&[b, t, h, hd])?.try_transpose(&[0, 2, 1, 3])?.try_rope(&env.cos, &env.sin, false)?;
    let k = yk.try_reshape(&[b, t, hkv, hd])?.try_transpose(&[0, 2, 1, 3])?.try_rope(&env.cos, &env.sin, false)?;
    let v = yv.try_reshape(&[b, t, hkv, hd])?.try_transpose(&[0, 2, 1, 3])?;
    // constant relative table -s_h ([B, H, T, 2]: extent 1, every bucket the same)
    let rel = ex.sinks.try_neg()?.try_reshape(&[1, h, 1, 1])?.try_broadcast_to(&[b, h, t, 2])?;
    let window = if go.config.is_swa[i] { env.swa_w } else { 0 };
    let attend = |kb: &Array, vb: &Array, tk: usize| {
        if fast_attn {
            crate::inkling2::try_fast_rel_sink_attention(&q, kb, vb, &rel, tk, env.off32, window, 1)
        } else {
            crate::inkling2::try_rel_sink_attention(&q, kb, vb, &rel, tk, env.off32, window, 1)
        }
    };
    let o = match cache {
        None => attend(&k, &v, t)?,
        Some(ca) => {
            let (kb, vb) = ca.append_kv_raw(i, &k, &v)?;
            let o = attend(&kb, &vb, env.need)?;
            new_kv.push(Some((crate::kvcache::KvPlane::Single(kb), crate::kvcache::KvPlane::Single(vb))));
            o
        }
    };
    o.try_transpose(&[0, 2, 1, 3])?.try_reshape(&[b, t, h * hd])
}

/// One gpt-oss decoder layer parameterized by adapter hooks (keeps M4 `gpt_oss` free of M5 `lora`
/// / `checkpoint` upward edges while sharing the exact sink-attention, SWA, routing, offloaded
/// MoE, and T2 `swiglu_oai` implementation across inference, LoRA/DoRA/IA³, and checkpoint replay).
#[allow(clippy::too_many_arguments)]
pub(crate) fn layer_with<FQkv, FO, FDownIn, FExp>(
    model: &LlamaModel,
    go: &GptOssExtra,
    env: &GptOssEnv,
    x: &Array,
    i: usize,
    cache: Option<&KvCache>,
    new_kv: &mut GptOssKvBuf,
    allow_fast: bool,
    has_exp_lora: [bool; 3],
    adapt_qkv: FQkv,
    adapt_o: FO,
    adapt_down_in: FDownIn,
    adapt_exp: FExp,
) -> Result<Array>
where
    FQkv: FnOnce(Vec<Array>, &Array) -> Result<Vec<Array>>,
    FO: FnOnce(&crate::nn::Linear, &Array, MatmulImpl) -> Result<Array>,
    FDownIn: FnOnce(&Array, &Array) -> Result<Array>,
    FExp: Fn(usize, &Experts, &Array, &Array, &Array, MatmulImpl) -> Result<Array>,
{
    let c = &model.config;
    let layer = &model.layers[i];
    let ex = &go.layers[i];
    let tracing = crate::grad::is_tracing();
    let mm = if !allow_fast || tracing { MatmulImpl::Exact } else { model.effective_matmul() };
    let Mixer::Attention(a) = &layer.mixer else {
        return Err(Error::Internal("gpt-oss layer has a non-attention mixer".into()));
    };
    let hn = layer.input_norm.forward(x)?;
    let qkv = adapt_qkv(a.qkv.forward_with(&hn, mm)?, &hn)?;
    let [yq, yk, yv] = qkv.as_slice() else {
        return Err(Error::Internal("gpt-oss qkv yields three outputs".into()));
    };
    let o = attend_layer(model, go, env, i, yq, yk, yv, cache, new_kv, allow_fast)?;
    let u = x.try_binary(&adapt_o(&a.o, &o, mm)?, BinaryOp::Add)?;
    let h2 = layer.post_attn_norm.forward(&u)?.try_reshape(&[env.b * env.t, c.hidden_size])?;

    let FeedForward::Moe(moe) = &layer.mlp else {
        return Err(Error::Internal("gpt-oss layer mlp must be a sparse MoE".into()));
    };
    let (rows, d) = (h2.shape()[0], h2.shape()[1]);
    let top_k = go.config.num_experts_per_tok;
    let logits = moe.router.forward_with(&h2, mm)?;
    let (idx, w) = route_softmax_selected(&logits, top_k, h2.dtype())?;
    let hb = h2.try_reshape(&[rows, 1, d])?.try_broadcast_to(&[rows, top_k, d])?;
    let fast_moe = allow_fast && !tracing && mm == MatmulImpl::Fast;
    let y = if let Experts::Offloaded(h_off) = &moe.down {
        if has_exp_lora.iter().any(|&v| v) {
            return Err(Error::Unsupported("LoRA adapters on offloaded gpt-oss MoE experts are not supported".into()));
        }
        run_offloaded_moe(h_off, &hb, &idx, ex, mm)?
    } else {
        let act = match (fast_moe && !has_exp_lora[0] && !has_exp_lora[1], &moe.gate, &moe.up) {
            (true, Experts::Gguf { w: gw }, Experts::Gguf { w: uw }) => {
                hb.try_fast_gather_gguf_swiglu_oai(&idx, gw, uw, &ex.gate_bias, &ex.up_bias, SWIGLU_OAI_ALPHA, SWIGLU_OAI_LIMIT)?
            }
            _ => {
                let g = adapt_exp(0, &moe.gate, &hb, &idx, &ex.gate_bias, mm)?;
                let u_p = adapt_exp(1, &moe.up, &hb, &idx, &ex.up_bias, mm)?;
                swiglu_oai(&g, &u_p, SWIGLU_OAI_ALPHA, SWIGLU_OAI_LIMIT)?
            }
        };
        match (fast_moe && !has_exp_lora[2], &moe.down) {
            (true, Experts::Gguf { w: dw }) => act.try_fast_gather_gguf_matmul_bias(&idx, dw, &ex.down_bias)?,
            _ => {
                let a_in = adapt_down_in(&act, &idx)?;
                adapt_exp(2, &moe.down, &a_in, &idx, &ex.down_bias, mm)?
            }
        }
    };
    let out = combine(&w, &y)?;
    if crate::prune::reap_collect::is_active() {
        let _reap_blk = crate::prune::reap_collect::enter_block(i);
        crate::prune::reap_collect::tap_direct_moe(&idx, &w, &y, None, &out)?;
    }
    let x = u.try_binary(&out.try_reshape(&[env.b, env.t, c.hidden_size])?.try_astype(env.dt)?, BinaryOp::Add)?;
    crate::steer::hook(&model.steer, i, x, env.offset, env.end)
}

/// gpt-oss decoder hidden forward with optional `(stop_at, tap_mask)` residual tapping for
/// [`LlamaModel::hidden_states_at`] and [`LlamaModel::forward_tapped`]: the tapped tensor of
/// block `i` is its post-block residual after the [`LlamaModel::steer`] hook (`[b * T, D]`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn forward_hidden_tapped(
    model: &LlamaModel,
    go: &GptOssExtra,
    tokens: &[u32],
    b: usize,
    cache: Option<&mut KvCache>,
    rope_len: Option<u64>,
    tap: Option<(usize, &[bool])>,
) -> Result<(Array, Vec<Option<Array>>)> {
    let (mut x, env) = prepare_env(model, go, tokens, b, cache.as_deref(), rope_len)?;
    let c = &model.config;
    let n = model.layers.len();
    crate::steer::check(&model.steer, n, b)?;
    let mut new_kv = Vec::with_capacity(n);
    let stop_at = tap.map_or(n.saturating_sub(1), |(s, _)| s);
    let mut captured: Vec<Option<Array>> = vec![None; n];
    for i in 0..=stop_at.min(n.saturating_sub(1)) {
        x = layer_with(
            model,
            go,
            &env,
            &x,
            i,
            cache.as_deref(),
            &mut new_kv,
            true,
            [false; 3],
            |base, _| Ok(base),
            |lin, o, mm| lin.forward_with(o, mm),
            |a, _| Ok(a.clone()),
            |_, ex, inp, idx, bias, mm| add_expert_bias(&ex.forward_with(inp, idx, mm)?, bias, idx),
        )?;
        if let Some((_, mask)) = tap
            && mask[i]
        {
            captured[i] = Some(x.try_reshape(&[env.b * env.t, c.hidden_size])?);
        }
    }
    if let Some(ca) = cache {
        ca.commit(new_kv, vec![None; n], env.t);
    }
    Ok((x.try_reshape(&[env.b * env.t, c.hidden_size])?, captured))
}
