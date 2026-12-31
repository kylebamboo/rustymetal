//! Per-`N`-layer activation checkpointing (`LlamaModel::checkpoint_every`), selective per-layer
//! masking (`LlamaModel::checkpoint_mask`), and op-level SAC (`LlamaModel::sac_enabled`): shared
//! custom-VJP registration, the replay model snapshot, and the generic decoder loop's chunk helper
//! (`docs/FP_CONTRACT_GRAD_CHECKPOINT.md` §1).

pub(crate) mod sac;

use crate::lora::LoraAdapter;
use crate::moe::Experts;
use crate::nn::{LlamaModel, Mixer, RmsNorm};
use crate::{Array, AttnImpl, AttnMask, BinaryOp, Dtype, Error, Result};
mod score_only;
pub(crate) use score_only::{hidden_exact_for_scoring, hidden_exact_triplet};

use std::collections::HashSet;
use std::sync::atomic::{AtomicU64, Ordering};

static CHECKPOINT_REPLAY_COUNT: AtomicU64 = AtomicU64::new(0);

/// Test-only counter incremented whenever a checkpointed chunk executes reverse-mode replay.
#[doc(hidden)]
pub fn checkpoint_replay_count_for_test() -> u64 {
    CHECKPOINT_REPLAY_COUNT.load(Ordering::Relaxed)
}

/// Collect trainable open-extent Bucket B dense leaves inside decoder layers `[lo, hi)`
/// (`docs/FP_CONTRACT_EXTENT.md`).
pub(crate) fn extent_chunk_leaves(model: &LlamaModel, lo: usize, hi: usize) -> Vec<Array> {
    model.extent_chunk_leaves(lo, hi)
}

/// Whether reverse-mode gradient tracing is currently active (re-exported for `nn` / `nemotron_h`
/// so lower layers do not need a direct cross-layer edge to `grad`).
pub(crate) fn is_tracing() -> bool {
    crate::grad::is_tracing()
}

/// Run `f` with `is_tracing()` temporarily suppressed (`no_grad`) so frozen prefix layers match
/// `forward_prefix_until` at 0-ULP without adding cross-layer edges from `nn` to `grad`.
pub(crate) fn without_tracing<T>(f: impl FnOnce() -> T) -> T {
    crate::grad::without_tracing(f)
}

/// Lazy stop-gradient (`0-ULP` identity forward, zero cotangent propagated backward).
pub(crate) fn stop_grad(x: &Array) -> Result<Array> {
    let out = x.try_copy()?;
    crate::grad::register_custom_vjp(&out, Vec::new(), |_g, _active| Ok(Vec::new()));
    Ok(out)
}

/// Whether activation checkpointing is eligible for this forward: reverse-mode tracing, a
/// nonzero interval, an installed model-owned adapter OR open-extent trainable leaves, and no
/// thread-local shared/override adapter (`docs/FP_CONTRACT_GRAD_CHECKPOINT.md` §1,
/// `docs/FP_CONTRACT_EXTENT.md`).
pub(crate) fn enabled(model: &LlamaModel) -> bool {
    model.checkpoint_schedule_active()
        && (model.adapter.is_some() || model.has_extent_trainable_leaves())
        && crate::grad::is_tracing()
        && !matches!(model.active_adapter(), crate::lora::ActiveAdapter::Shared(..))
}

/// Register the custom multi-output VJP of one checkpointed chunk with optional additional
/// trainable leaves (e.g. open extent router/scale/expert leaves in `[lo, hi)` and captured
/// per-layer router tensors).
pub(crate) fn register_chunk_multi_with_leaves<F>(
    model: &LlamaModel,
    lo: usize,
    hi: usize,
    extra_leaves: Vec<Array>,
    x_in: &Array,
    x_outs: &[Array],
    replay: F,
) -> Result<()>
where
    F: Fn(&LlamaModel, &Array) -> Result<Vec<Array>> + 'static,
{
    let mut inputs = vec![x_in.clone()];
    if let Some(ad) = model.adapter.as_ref() {
        inputs.extend(ad.chunk_leaves(model, lo, hi)?);
    }
    inputs.extend(extent_chunk_leaves(model, lo, hi));
    for leaf in extra_leaves {
        if !inputs.iter().any(|a| a.ptr_id() == leaf.ptr_id()) {
            inputs.push(leaf);
        }
    }
    let mut seen: HashSet<*const crate::array::Node> = HashSet::with_capacity(inputs.len());
    for a in &inputs {
        if !seen.insert(a.ptr_id()) {
            return Err(Error::Internal(format!(
                "checkpoint: duplicate input node in chunk [{lo}, {hi})"
            )));
        }
    }
    let mut seen_out: HashSet<*const crate::array::Node> = HashSet::with_capacity(x_outs.len());
    for o in x_outs {
        if !seen_out.insert(o.ptr_id()) {
            return Err(Error::Internal(format!(
                "checkpoint: duplicate output node in chunk [{lo}, {hi})"
            )));
        }
    }
    let n_in = inputs.len();
    let primals = inputs.clone();
    let snap = model.replay_snapshot()?;
    let ctx = crate::lora::DropoutCtx::snapshot();
    crate::grad::register_custom_vjp_multi(x_outs, inputs, move |cots, active| {
        if !primals.iter().any(|a| active.contains(&a.ptr_id())) {
            return Ok(vec![None; n_in]);
        }
        let active_idx: Vec<usize> = cots
            .iter()
            .enumerate()
            .filter_map(|(i, c)| c.is_some().then_some(i))
            .collect();
        if active_idx.is_empty() {
            return Ok(vec![None; n_in]);
        }
        let active_cots: Vec<Array> = active_idx
            .iter()
            .filter_map(|&i| cots[i].clone())
            .collect();
        CHECKPOINT_REPLAY_COUNT.fetch_add(1, Ordering::Relaxed);
        let _restore = ctx.restore();
        let (_, grads) = crate::grad::vjp(
            |p| {
                let _replay = crate::array::train_trace::phase(crate::array::train_trace::Phase::Replay);
                let all = replay(&snap, &p[0])?;
                active_idx
                    .iter()
                    .map(|&i| {
                        all.get(i).cloned().ok_or_else(|| {
                            Error::Internal(format!("checkpoint replay output {i} out of range"))
                        })
                    })
                    .collect()
            },
            &primals,
            &active_cots,
        )?;
        Ok(grads.into_iter().map(Some).collect())
    });
    Ok(())
}

/// Register the custom VJP of one checkpointed chunk with optional additional trainable leaves
/// (e.g. open extent router/scale/expert leaves in `[lo, hi)`).
pub(crate) fn register_chunk_with_leaves<F>(
    model: &LlamaModel,
    lo: usize,
    hi: usize,
    extra_leaves: Vec<Array>,
    x_in: &Array,
    x_out: &Array,
    replay: F,
) -> Result<()>
where
    F: Fn(&LlamaModel, &Array) -> Result<Array> + 'static,
{
    register_chunk_multi_with_leaves(
        model,
        lo,
        hi,
        extra_leaves,
        x_in,
        std::slice::from_ref(x_out),
        move |snap, xin| Ok(vec![replay(snap, xin)?]),
    )
}

/// Register the custom VJP of one checkpointed chunk: `x_out` (the chunk's output residual) is
/// replaced for backward by a replay through `replay` from the chunk input `x_in` over the
/// active adapter and open-extent chunk leaves, with the captured dropout context restored.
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
    register_chunk_with_leaves(model, lo, hi, Vec::new(), x_in, x_out, replay)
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
            |p| {
                let _replay = crate::array::train_trace::phase(crate::array::train_trace::Phase::Replay);
                Ok(vec![replay(&snap, p)?])
            },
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
    /// Fail-closed upfront check that `self` supports activation-checkpoint replay (architecture
    /// capability, non-multimodal, and no `Experts::Offloaded` layers).
    pub(crate) fn check_replay_supported(&self) -> Result<()> {
        if self.checkpoint_mask.is_some() || self.sac_enabled {
            self.validate_checkpoint_schedule()?;
        }
        if !self.arch_caps().surgery.supports_grad_checkpoint || self.media.is_some() {
            return Err(Error::Unsupported("activation checkpoint replay is not supported on this architecture".into()));
        }
        if self.layers.iter().any(|l| {
            matches!(
                &l.mlp,
                crate::nn::FeedForward::Moe(m)
                    if matches!(m.gate, Experts::Offloaded(_))
                        || matches!(m.up, Experts::Offloaded(_))
                        || matches!(m.down, Experts::Offloaded(_))
            )
        }) {
            return Err(Error::Unsupported(
                "checkpoint: activation checkpointing is not supported with offloaded MoE experts".into(),
            ));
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
        if let Some(g4) = self.gemma4.as_deref()
            && g4.layers.iter().any(|l| {
                l.moe.as_ref().is_some_and(|m| {
                    matches!(m.gate_exps, Experts::Offloaded(_))
                        || matches!(m.up_exps, Experts::Offloaded(_))
                        || matches!(m.down_exps, Experts::Offloaded(_))
                })
            })
        {
            return Err(Error::Unsupported(
                "checkpoint: activation checkpointing is not supported with offloaded MoE experts".into(),
            ));
        }
        if self.has_offloaded_nh_experts() {
            return Err(Error::Unsupported(
                "checkpoint: activation checkpointing is not supported with offloaded MoE experts".into(),
            ));
        }
        Ok(())
    }

    /// A forward-only replica of this model for checkpoint replay: the same `Array` handles
    /// (same leaf identities and values), the same adapter identity/dropout slots (fresh `-B`
    /// caches), and the same architecture extras. Only the replay-capable architectures (Gemma 4,
    /// Muse-Glimmer, Inkling 2 / Inkling 2 Loop, Llama 4, gpt-oss, Nanbeige, MiniCPM 5,
    /// Qwen4, and the generic decoder) can be snapshotted.
    pub(crate) fn replay_snapshot(&self) -> Result<LlamaModel> {
        self.check_replay_supported()?;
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
            qwen4: self.qwen4.clone(),
            llama4: self.llama4.clone(),
            inkling2: self.inkling2.clone(),
            muse: self.muse.clone(),
            gemma4: self.gemma4.clone(),
            deepseek2: None,
            glm5: None,
            gpt_oss: self.gpt_oss.clone(),
            nemotron_h: self.nemotron_h.clone(),
            nemochonk: None,
            deepseek41: None,
            nanbeige: self.nanbeige,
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
            // Replays are forward-only and never traced; keep all schedule fields off defensively.
            checkpoint_every: 0,
            checkpoint_mask: None,
            sac_enabled: false,
            sac_family: self.sac_family,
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
    pub fast_add_norm_ok: bool,
}

pub(crate) enum GenericKv<'a> {
    Stock,
    Capture(&'a mut Vec<(Array, Array)>),
    Append(&'a (Array, Array)),
    Sequence(&'a crate::lora::SequenceBank<'a>),
}

/// One generic attention decoder layer (no KV cache: the uncached / checkpointed training path),
/// matching the cached loop in `nn/model.rs`. When `allow_fast` is `true`, preserves eligible
/// `ExecMode::Fast` QKV norm/RoPE, residual add/RMSNorm, and residual epilogue dispatches while
/// keeping exact attention; checkpoint replay passes `allow_fast = false` to stay Exact.
pub(crate) fn generic_layer(model: &LlamaModel, env: &GenericEnv, x: &Array, i: usize, allow_fast: bool) -> Result<Array> {
    generic_layer_with_kv(model, env, x, i, allow_fast, GenericKv::Stock)
}

pub(crate) fn generic_layer_with_kv(
    model: &LlamaModel,
    env: &GenericEnv,
    x: &Array,
    i: usize,
    allow_fast: bool,
    kv: GenericKv<'_>,
) -> Result<Array> {
    let sequence = match &kv {
        GenericKv::Sequence(route) => Some(*route),
        _ => None,
    };
    let c = &model.config;
    let dev = model.device;
    let phys_i = i % model.layers.len();
    let layer = &model.layers[phys_i];
    let lora_ad = model.active_adapter();
    let lora = |m: crate::lora::Module| lora_ad.get(phys_i, m);
    use crate::lora::Module as M;
    let fast = allow_fast && model.exec_mode == crate::ExecMode::Fast;
    let norm_fast_ok = |x: &Array, norm: &RmsNorm| -> bool {
        allow_fast
            && env.fast_add_norm_ok
            && norm.weight.shape() == [c.hidden_size]
            && (norm.weight.dtype() == x.dtype() || norm.weight.dtype() == Dtype::F32)
            && norm.weight.device() == dev
    };
    let fast_or_unfused = |x: &Array, y: &Array, norm: &RmsNorm| -> Result<(Array, Array)> {
        if norm_fast_ok(x, norm) && y.dtype() == x.dtype() {
            x.try_fast_add_rms_norm(y, &norm.weight, norm.eps)
        } else {
            let s = x.try_binary(y, BinaryOp::Add)?;
            let h = norm.forward(&s)?;
            Ok((s, h))
        }
    };
    let h = layer.input_norm.forward(x)?;
    let a = match &layer.mixer {
        Mixer::Attention(a) => a,
        Mixer::Linear(la) => {
            let ads = [M::InProjQkv, M::InProjZ, M::InProjB, M::InProjA, M::OutProj].map(lora);
            let (y, _st, _steps, _lazy) = la.forward_adapted_spec(&h, None, &ads, model.effective_matmul(), false)?;
            let (x_next, hn) = fast_or_unfused(x, &y, &layer.post_attn_norm)?;
            let x = if allow_fast {
                crate::lora::feed_forward_add(model, phys_i, layer, &hn, &x_next)?
            } else {
                let yd = crate::lora::feed_forward(model, phys_i, layer, &hn)?;
                x_next.try_binary(&yd, BinaryOp::Add)?
            };
            return crate::steer::hook(&model.steer, i, x, env.offset, env.end);
        }
    };
    let qkv = a.qkv.forward_with(&h, model.effective_matmul())?;
    let qkv = if let Some(route) = sequence {
        score_only::adapt_projections(route, phys_i, &h, [M::Q, M::K, M::V], qkv)?
    } else {
        crate::lora::adapt_all(qkv, &h, &[lora(M::Q), lora(M::K), lora(M::V)])?
    };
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
    let (q, k, v) = if fast
        && dev == crate::Device::Gpu
        && !a.output_gate
        && env.q_temp.is_none()
        && let (Some(qn), Some(kn)) = (&a.q_norm, &a.k_norm)
        && let Some(qkv_out) = yq.try_fast_qkv_rms_norm_rope_if_eligible(
            true, yk, yv, &qn.weight, &kn.weight, &env.cos, &env.sin, c.head_dim, (qn.eps, kn.eps, 0.0), false, false,
        )?
    {
        qkv_out
    } else {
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
        (q, k, v)
    };
    let (k, v) = match kv {
        GenericKv::Stock | GenericKv::Sequence(_) => (k, v),
        GenericKv::Capture(layers) => {
            // Exact RoPE allocates its own contiguous K. V may still be a projection view.
            layers.push((k.clone(), v.try_copy()?));
            (k, v)
        }
        GenericKv::Append((prefix_k, prefix_v)) => (
            Array::try_concatenate(&[prefix_k, &k], 2)?,
            Array::try_concatenate(&[prefix_v, &v], 2)?,
        ),
    };
    let o = AttnImpl::Exact.attend(&q, &k, &v, env.scale, env.mask)?;
    let o = o.try_transpose(&[0, 2, 1, 3])?.try_reshape(&[env.b, env.t, c.num_heads * c.head_dim])?;
    let o = match &gate {
        Some(g) => o.try_binary(
            &crate::linear::sigmoid_f32(&g.try_astype(Dtype::F32)?)?.try_astype(o.dtype())?,
            BinaryOp::Mul,
        )?,
        None => o,
    };
    let (x_next, hn) = if let Some(route) = sequence {
        let base = a.o.forward_with(&o, crate::MatmulImpl::Exact)?;
        let yo = route.adapt(phys_i, M::O, &o, base)?;
        fast_or_unfused(x, &yo, &layer.post_attn_norm)?
    } else if norm_fast_ok(x, &layer.post_attn_norm) {
        let yo = crate::lora::linear_adapted(&a.o, &o, lora(M::O), model.effective_matmul())?;
        fast_or_unfused(x, &yo, &layer.post_attn_norm)?
    } else if allow_fast {
        let s = crate::lora::linear_adapted_add(&a.o, &o, x, lora(M::O), model.effective_matmul())?;
        let h = layer.post_attn_norm.forward(&s)?;
        (s, h)
    } else {
        let yo = crate::lora::linear_adapted(&a.o, &o, lora(M::O), model.effective_matmul())?;
        let s = x.try_binary(&yo, BinaryOp::Add)?;
        let h = layer.post_attn_norm.forward(&s)?;
        (s, h)
    };
    let x = if let Some(route) = sequence {
        let yd = score_only::feed_forward(route, phys_i, layer, &hn)?;
        x_next.try_binary(&yd, BinaryOp::Add)?
    } else if allow_fast {
        crate::lora::feed_forward_add(model, phys_i, layer, &hn, &x_next)?
    } else {
        let yd = crate::lora::feed_forward(model, phys_i, layer, &hn)?;
        x_next.try_binary(&yd, BinaryOp::Add)?
    };
    crate::steer::hook(&model.steer, i, x, env.offset, env.end)
}

/// Uncached generic decoder loop (`cache.is_none()`, non-checkpointed): preserves Fast QKV/norm/
/// residual dispatches (outside reverse-mode tracing), routes looped Nanbeige passes with
/// `dropout_pass_guard(pass)` and pass-clamped checkpointing when enabled, and applies Nanbeige's
/// inter-pass norm on attention mixers only.
pub(crate) fn hidden_uncached(model: &LlamaModel, x: Array, env: &GenericEnv, n: usize) -> Result<Array> {
    hidden_uncached_with_fast(model, x, env, n, !crate::grad::is_tracing())
}

fn hidden_uncached_with_fast(model: &LlamaModel, mut x: Array, env: &GenericEnv, n: usize, allow_fast: bool) -> Result<Array> {
    if let Some(nb) = model.nanbeige {
        let phys = nb.phys_layers;
        if phys != model.layers.len() || n != nb.logical_layers() {
            return Err(Error::Internal("Nanbeige loop layer count mismatch".into()));
        }
        if enabled(model) {
            return hidden_nanbeige_checkpointed(model, x, env, phys, nb.loops);
        }
        for pass in 0..nb.loops {
            let pass32 = u32::try_from(pass).map_err(|_| Error::Unsupported("loop pass exceeds u32".into()))?;
            let _pass_guard = crate::lora::dropout_pass_guard(pass32);
            for p in 0..phys {
                let i = pass * phys + p;
                x = generic_layer(model, env, &x, i, allow_fast)?;
                if nb.norm_after(i) && matches!(&model.layers[p].mixer, Mixer::Attention(_)) {
                    x = model.norm.forward(&x)?;
                }
            }
        }
        return x.try_reshape(&[env.b * env.t, model.config.hidden_size]);
    }
    for i in 0..n {
        x = generic_layer(model, env, &x, i, allow_fast)?;
    }
    x.try_reshape(&[env.b * env.t, model.config.hidden_size])
}

/// Looped Nanbeige activation checkpointing: clamps every `register_chunk` strictly within a
/// single pass `[0, phys)` so weight-tied physical leaves appear at most once per chunk (unique
/// `ptr_id()` invariant) and wraps each pass in `dropout_pass_guard(pass)` so `DropoutCtx`
/// snapshots and replays bit-identical per-pass Philox masks. The inter-pass `model.norm` runs
/// outside the chunk so any `modules_to_save` `FinalNorm` leaf keeps its gradient.
fn hidden_nanbeige_checkpointed(
    model: &LlamaModel,
    mut x: Array,
    env: &GenericEnv,
    phys: usize,
    loops: usize,
) -> Result<Array> {
    model.check_replay_supported()?;
    let every = model.checkpoint_every.max(1);
    for pass in 0..loops {
        let pass32 = u32::try_from(pass).map_err(|_| Error::Unsupported("loop pass exceeds u32".into()))?;
        let _pass_guard = crate::lora::dropout_pass_guard(pass32);
        let mut p_lo = 0;
        while p_lo < phys {
            let p_hi = (p_lo + every).min(phys);
            let x_in = x;
            let mut xc = x_in.clone();
            for p in p_lo..p_hi {
                xc = generic_layer(model, env, &xc, pass * phys + p, false)?;
            }
            let env_c = env.clone();
            register_chunk(model, p_lo, p_hi, &x_in, &xc, move |snap, xin| {
                let mut y = xin.clone();
                for p in p_lo..p_hi {
                    y = generic_layer(snap, &env_c, &y, pass * phys + p, false)?;
                }
                Ok(y)
            })?;
            x = xc;
            p_lo = p_hi;
        }
        if phys > 0
            && model.nanbeige.is_some_and(|nb| nb.norm_after(pass * phys + phys - 1))
            && matches!(&model.layers[phys - 1].mixer, Mixer::Attention(_))
        {
            x = model.norm.forward(&x)?;
        }
    }
    x.try_reshape(&[env.b * env.t, model.config.hidden_size])
}

/// Uncached Nanbeige training forward returning `(main_hidden, aux_hidden)` (`[b*T, D]` each),
/// capturing the exit state at `aux_pass` (`1..=loops - 1`) before the inter-pass norm so backward
/// accumulates the fork gradient `g_in^(k)` cleanly (including under activation checkpointing).
pub(crate) fn hidden_nanbeige_with_aux(
    model: &LlamaModel,
    tokens: &[u32],
    b: usize,
    aux_pass: usize,
) -> Result<(Array, Array)> {
    let Some(nb) = model.nanbeige else {
        return Err(Error::InvalidArgument("hidden_nanbeige_with_aux requires a Nanbeige looped model".into()));
    };
    if aux_pass == 0 || aux_pass >= nb.loops {
        return Err(Error::InvalidArgument(format!(
            "auxiliary loop exit pass {aux_pass} out of range 1..={}",
            nb.loops.saturating_sub(1)
        )));
    }
    let c = &model.config;
    let phys = nb.phys_layers;
    if phys != model.layers.len() {
        return Err(Error::Internal("Nanbeige loop layer count mismatch".into()));
    }
    let t = tokens.len() / b;
    let dev = model.device;
    let rotary = c.hybrid.as_ref().map_or(c.head_dim, |h| h.rotary_dim);
    let (cos, sin) = crate::rope::scaled_tables(0, t, rotary, c.rope_theta, &c.rope_scaling, t as u64, dev)?;
    let scale = 1.0 / (c.head_dim as f32).sqrt();
    let mask = AttnMask::Causal { offset: 0, window: model.swa_window()? };
    let mut x = model.embed.forward(tokens, dev)?.try_reshape(&[b, t, c.hidden_size])?;
    let q_temp = crate::nn::attn_temp_scale_array(c.attn_temp_scale, 0, t, x.dtype(), dev)?;
    let env = GenericEnv { b, t, offset: 0, end: t, cos, sin, scale, mask, q_temp, fast_add_norm_ok: false };
    let ck = enabled(model);
    if ck {
        model.check_replay_supported()?;
    }
    let every = model.checkpoint_every.max(1);
    let mut aux_out: Option<Array> = None;
    for pass in 0..nb.loops {
        let pass32 = u32::try_from(pass).map_err(|_| Error::Unsupported("loop pass exceeds u32".into()))?;
        let _pass_guard = crate::lora::dropout_pass_guard(pass32);
        if ck {
            let mut p_lo = 0;
            while p_lo < phys {
                let p_hi = (p_lo + every).min(phys);
                let x_in = x;
                let mut xc = x_in.clone();
                for p in p_lo..p_hi {
                    xc = generic_layer(model, &env, &xc, pass * phys + p, false)?;
                }
                let env_c = env.clone();
                register_chunk(model, p_lo, p_hi, &x_in, &xc, move |snap, xin| {
                    let mut y = xin.clone();
                    for p in p_lo..p_hi {
                        y = generic_layer(snap, &env_c, &y, pass * phys + p, false)?;
                    }
                    Ok(y)
                })?;
                x = xc;
                p_lo = p_hi;
            }
        } else {
            for p in 0..phys {
                x = generic_layer(model, &env, &x, pass * phys + p, false)?;
            }
        }
        if pass + 1 == aux_pass {
            aux_out = Some(x.try_reshape(&[b * t, c.hidden_size])?);
        }
        if phys > 0
            && nb.norm_after(pass * phys + phys - 1)
            && matches!(&model.layers[phys - 1].mixer, Mixer::Attention(_))
        {
            x = model.norm.forward(&x)?;
        }
    }
    let main_out = x.try_reshape(&[b * t, c.hidden_size])?;
    let aux_out = aux_out.ok_or_else(|| Error::Internal("missing Nanbeige auxiliary exit output".into()))?;
    Ok((main_out, aux_out))
}

/// The generic decoder `hidden` loop with per-`N`-layer activation checkpointing: each chunk
/// `[lo, hi)` is replayed from its input residual and registered as a custom VJP, then the final
/// residual is reshaped to `[b * t, hidden]`.
pub(crate) fn hidden_generic(model: &LlamaModel, mut x: Array, env: &GenericEnv, n: usize) -> Result<Array> {
    model.validate_checkpoint_schedule()?;
    model.check_replay_supported()?;
    if model.sac_enabled {
        return sac::hidden_generic_sac(model, x, env, n);
    }
    if let Some(mask) = model.checkpoint_mask.as_deref() {
        for (i, &selected) in mask.iter().enumerate() {
            if selected {
                let x_in = x;
                let xc = generic_layer(model, env, &x_in, i, false)?;
                let env_c = env.clone();
                register_chunk(model, i, i + 1, &x_in, &xc, move |snap, xin| {
                    generic_layer(snap, &env_c, xin, i, false)
                })?;
                x = xc;
            } else {
                x = generic_layer(model, env, &x, i, false)?;
            }
        }
        return x.try_reshape(&[env.b * env.t, model.config.hidden_size]);
    }
    let every = model.checkpoint_every.max(1);
    let mut lo = 0;
    while lo < n {
        let hi = (lo + every).min(n);
        let x_in = x;
        let mut xc = x_in.clone();
        for i in lo..hi {
            xc = generic_layer(model, env, &xc, i, false)?;
        }
        let env_c = env.clone();
        register_chunk(model, lo, hi, &x_in, &xc, move |snap, xin| {
            let mut y = xin.clone();
            for i in lo..hi {
                y = generic_layer(snap, &env_c, &y, i, false)?;
            }
            Ok(y)
        })?;
        x = xc;
        lo = hi;
    }
    x.try_reshape(&[env.b * env.t, model.config.hidden_size])
}
