//! Per-`N`-layer activation checkpointing (`LlamaModel::checkpoint_every`): shared custom-VJP
//! registration, the replay model snapshot, and the generic decoder loop's chunk helper
//! (`docs/FP_CONTRACT_GRAD_CHECKPOINT.md` §1).

use crate::lora::LoraAdapter;
use crate::moe::Experts;
use crate::nn::{LlamaModel, Mixer, RmsNorm};
use crate::{Array, AttnImpl, AttnMask, BinaryOp, Dtype, Error, Result};
use std::collections::HashSet;

/// Whether activation checkpointing is eligible for this forward: reverse-mode tracing, a
/// nonzero interval, an installed model-owned adapter (chunks register only adapter leaves, so
/// base-weight gradients would otherwise be dropped), and no thread-local shared/override
/// adapter (only the model-owned adapter has a checkpoint leaf map;
/// `docs/FP_CONTRACT_GRAD_CHECKPOINT.md` §1).
pub(crate) fn enabled(model: &LlamaModel) -> bool {
    model.checkpoint_every > 0
        && model.adapter.is_some()
        && crate::grad::is_tracing()
        && !matches!(model.active_adapter(), crate::lora::ActiveAdapter::Shared(_))
}

/// Register the custom VJP of one checkpointed chunk: `x_out` (the chunk's output residual) is
/// replaced for backward by a replay through `replay` from the chunk input `x_in` over the
/// active adapter's chunk leaves, with the captured dropout context restored for the replay.
pub(crate) fn register_chunk<F>(
    model: &LlamaModel,
    lo: usize,
    hi: usize,
    x_in: &Array,
    x_out: &Array,
    replay: F,
) -> Result<()>
where
    F: Fn(&LlamaModel, &Array) -> Result<Array> + 'static,
{
    let mut inputs = vec![x_in.clone()];
    if let Some(ad) = model.adapter.as_ref() {
        inputs.extend(ad.chunk_leaves(model, lo, hi)?);
    }
    let n_in = inputs.len();
    let primals = inputs.clone();
    let snap = model.replay_snapshot()?;
    let ctx = crate::lora::DropoutCtx::snapshot();
    crate::grad::register_custom_vjp(x_out, inputs, move |g, active| {
        if !primals.iter().any(|a| active.contains(&a.ptr_id())) {
            return Ok(vec![None; n_in]);
        }
        let _restore = ctx.restore();
        let (_, grads) = crate::grad::vjp(|p| Ok(vec![replay(&snap, &p[0])?]), &primals, std::slice::from_ref(g))?;
        Ok(grads.into_iter().map(Some).collect())
    });
    Ok(())
}

/// Register a custom multi-input checkpointed chunk for Inkling 2 / Inkling 2 Loop
/// (`docs/FP_CONTRACT_GRAD_CHECKPOINT.md` §1.1):
/// - Validates physical layer bounds (`ip < ink.layers.len()`) and fail-closed `ptr_id()`
///   uniqueness across `inputs` (preventing silent 2x gradient accumulation in `grad::backward`).
/// - Snapshots `model.replay_snapshot()` (refusing `Experts::Offloaded`) and `DropoutCtx`
///   (preserving loop `pass: u32`).
/// - Inside replay, passes **all** boundary + leaf `primals` to inner `grad::vjp` so inner DFS
///   stops strictly at the chunk boundary, and masks returned cotangents to outer `active`.
pub(crate) fn register_inkling2_chunk<F>(
    model: &LlamaModel,
    kind: &'static str,
    ip: usize,
    inputs: Vec<Array>,
    x_out: &Array,
    replay: F,
) -> Result<()>
where
    F: Fn(&LlamaModel, &[Array]) -> Result<Array> + 'static,
{
    if let Some(ink) = model.inkling2.as_deref()
        && ip >= ink.layers.len()
    {
        return Err(Error::Internal(format!(
            "checkpoint: invalid Inkling 2 chunk layer ip={ip} for {} physical layers",
            ink.layers.len()
        )));
    }
    let mut seen: HashSet<*const crate::array::Node> = HashSet::with_capacity(inputs.len());
    for a in &inputs {
        if !seen.insert(a.ptr_id()) {
            return Err(Error::Internal(format!(
                "checkpoint: duplicate input node in Inkling 2 chunk ({kind}, ip={ip})"
            )));
        }
    }
    let n_in = inputs.len();
    let primals = inputs.clone();
    let snap = model.replay_snapshot()?;
    let ctx = crate::lora::DropoutCtx::snapshot();
    crate::grad::register_custom_vjp(x_out, inputs, move |g, active| {
        if !primals.iter().any(|a| active.contains(&a.ptr_id())) {
            return Ok(vec![None; n_in]);
        }
        let _restore = ctx.restore();
        let (_, grads) = crate::grad::vjp(
            |p| Ok(vec![replay(&snap, p)?]),
            &primals,
            std::slice::from_ref(g),
        )?;
        Ok(primals
            .iter()
            .zip(grads)
            .map(|(p, gr)| active.contains(&p.ptr_id()).then_some(gr))
            .collect())
    });
    Ok(())
}

impl LlamaModel {
    /// A forward-only replica of this model for checkpoint replay: the same `Array` handles
    /// (same leaf identities and values), the same adapter identity/dropout slots (fresh `-B`
    /// caches), and the same architecture extras. Only the replay-capable architectures (Gemma 4,
    /// Muse-Glimmer, Inkling 2 / Inkling 2 Loop, and the generic decoder) can be snapshotted.
    pub(crate) fn replay_snapshot(&self) -> Result<LlamaModel> {
        if self.qwen4.is_some()
            || self.llama4.is_some()
            || self.deepseek2.is_some()
            || self.glm5.is_some()
            || self.gpt_oss.is_some()
            || self.nemotron_h.is_some()
            || self.nemochonk.is_some()
            || self.nanbeige.is_some()
            || self.media.is_some()
        {
            return Err(Error::Unsupported("activation checkpoint replay is not supported on this architecture".into()));
        }
        if let Some(ink) = self.inkling2.as_deref()
            && ink.layers.iter().any(|l| {
                matches!(l.moe.gate_up, Experts::Offloaded(_)) || matches!(l.moe.down, Experts::Offloaded(_))
            })
        {
            return Err(Error::Unsupported(
                "checkpoint: activation checkpointing is not supported with offloaded MoE experts".into(),
            ));
        }
        Ok(LlamaModel {
            config: self.config.clone(),
            embed: self.embed.clone(),
            layers: self.layers.clone(),
            norm: self.norm.clone(),
            lm_head: self.lm_head.clone(),
            device: self.device,
            adapter: self.adapter.as_ref().map(LoraAdapter::replay_snapshot),
            attn_impl: self.attn_impl,
            matmul_impl: self.matmul_impl,
            exec_mode: self.exec_mode,
            install_in_progress: false,
            steer: self.steer.clone(),
            decoder_prefix: self.decoder_prefix.clone(),
            lm_head_prefix: self.lm_head_prefix.clone(),
            qwen4: None,
            llama4: None,
            inkling2: self.inkling2.clone(),
            muse: self.muse.clone(),
            gemma4: self.gemma4.clone(),
            deepseek2: None,
            glm5: None,
            gpt_oss: None,
            nemotron_h: None,
            nemochonk: None,
            nanbeige: None,
            f32_residual: self.f32_residual,
            media: None,
            sampling_arch: self.sampling_arch,
            source_dir: self.source_dir.clone(),
            max_position_embeddings: self.max_position_embeddings,
            pooling_type: self.pooling_type,
            w0_identity: self.w0_identity.clone(),
            wsp_mutated: self.wsp_mutated,
            wsp_patch_digest: self.wsp_patch_digest,
            wsp_edit_epoch: self.wsp_edit_epoch,
            // Replays are forward-only and never traced; keep the flag off defensively.
            checkpoint_every: 0,
        })
    }
}

/// Environment of the generic decoder loop shared by its forward layers and checkpoint chunks.
#[derive(Clone)]
pub(crate) struct GenericEnv {
    pub b: usize,
    pub t: usize,
    pub offset: usize,
    pub end: usize,
    pub cos: Array,
    pub sin: Array,
    pub scale: f32,
    pub mask: AttnMask,
    pub q_temp: Option<Array>,
}

/// One generic attention decoder layer (no KV cache: the checkpointed training path), the same
/// op sequence as the unchunked loop in `nn/model.rs`.
fn generic_layer(model: &LlamaModel, env: &GenericEnv, x: &Array, i: usize) -> Result<Array> {
    let c = &model.config;
    let layer = &model.layers[i];
    let lora_ad = model.active_adapter();
    let lora = |m: crate::lora::Module| lora_ad.get(i, m);
    use crate::lora::Module as M;
    let h = layer.input_norm.forward(x)?;
    let a = match &layer.mixer {
        Mixer::Attention(a) => a,
        Mixer::Linear(la) => {
            let ads = [M::InProjQkv, M::InProjZ, M::InProjB, M::InProjA, M::OutProj].map(lora);
            let (y, _st, _steps, _lazy) = la.forward_adapted_spec(&h, None, &ads, model.effective_matmul(), false)?;
            let x = x.try_binary(&y, BinaryOp::Add)?;
            let yd = crate::lora::feed_forward(model, i, layer, &layer.post_attn_norm.forward(&x)?)?;
            let x = x.try_binary(&yd, BinaryOp::Add)?;
            return crate::steer::hook(&model.steer, i, x, env.offset, env.end);
        }
    };
    let qkv = crate::lora::adapt_all(
        a.qkv.forward_with(&h, model.effective_matmul())?,
        &h,
        &[lora(M::Q), lora(M::K), lora(M::V)],
    )?;
    let [yq, yk, yv] = qkv.as_slice() else {
        return Err(Error::Internal("qkv yields three outputs".into()));
    };
    let (yq, gate) = if a.output_gate {
        let qg = yq.try_reshape(&[env.b, env.t, c.num_heads, 2 * c.head_dim])?;
        let gate = qg.try_slice(-1, c.head_dim, 2 * c.head_dim)?.try_reshape(&[env.b, env.t, c.num_heads * c.head_dim])?;
        (qg.try_slice(-1, 0, c.head_dim)?, Some(gate))
    } else {
        (yq.clone(), None)
    };
    let yq = &yq;
    let heads = |y: &Array, n: usize, norm: &Option<RmsNorm>| -> Result<Array> {
        let y = y.try_reshape(&[env.b, env.t, n, c.head_dim])?.try_transpose(&[0, 2, 1, 3])?;
        match norm {
            Some(nm) => nm.forward(&y),
            None => Ok(y),
        }
    };
    let q = heads(yq, c.num_heads, &a.q_norm)?.try_rope(&env.cos, &env.sin, false)?;
    let q = match &env.q_temp {
        Some(ts) => q.try_binary(ts, BinaryOp::Mul)?,
        None => q,
    };
    let k = heads(yk, c.num_kv_heads, &a.k_norm)?.try_rope(&env.cos, &env.sin, false)?;
    let v = heads(yv, c.num_kv_heads, &None)?;
    let o = AttnImpl::Exact.attend(&q, &k, &v, env.scale, env.mask)?;
    let o = o.try_transpose(&[0, 2, 1, 3])?.try_reshape(&[env.b, env.t, c.num_heads * c.head_dim])?;
    let o = match &gate {
        Some(g) => o.try_binary(
            &crate::linear::sigmoid_f32(&g.try_astype(Dtype::F32)?)?.try_astype(o.dtype())?,
            BinaryOp::Mul,
        )?,
        None => o,
    };
    let yo = crate::lora::linear_adapted(&a.o, &o, lora(M::O), model.effective_matmul())?;
    let x = x.try_binary(&yo, BinaryOp::Add)?;
    let yd = crate::lora::feed_forward(model, i, layer, &layer.post_attn_norm.forward(&x)?)?;
    let x = x.try_binary(&yd, BinaryOp::Add)?;
    crate::steer::hook(&model.steer, i, x, env.offset, env.end)
}

/// The generic decoder `hidden` loop with per-`N`-layer activation checkpointing: each chunk
/// `[lo, hi)` is replayed from its input residual and registered as a custom VJP, then the final
/// residual is reshaped to `[b * t, hidden]`.
pub(crate) fn hidden_generic(model: &LlamaModel, mut x: Array, env: &GenericEnv, n: usize) -> Result<Array> {
    let every = model.checkpoint_every.max(1);
    let mut lo = 0;
    while lo < n {
        let hi = (lo + every).min(n);
        let x_in = x;
        let mut xc = x_in.clone();
        for i in lo..hi {
            xc = generic_layer(model, env, &xc, i)?;
        }
        let env_c = env.clone();
        register_chunk(model, lo, hi, &x_in, &xc, move |snap, xin| {
            let mut y = xin.clone();
            for i in lo..hi {
                y = generic_layer(snap, &env_c, &y, i)?;
            }
            Ok(y)
        })?;
        x = xc;
        lo = hi;
    }
    x.try_reshape(&[env.b * env.t, model.config.hidden_size])
}
