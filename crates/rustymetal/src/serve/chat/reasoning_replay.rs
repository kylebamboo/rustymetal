//! In-place turn rewind and replay of the visible assistant delta.

use crate::kvcache::rewind::{
    HostTensorBlob, MTP_LAST_HC_MAX_BYTES, RingInsertOutcome, TurnCheckpoint, TurnRewindRing,
    capture_turn_checkpoint, hash_tokens, restore_checkpoint_into_cache,
};
use crate::kvcache::{KvCache, KvPlane, KvQuant, KvUse, NewKv, check_memory};
use crate::mtp::MtpState;
use crate::nn::LlamaModel;
use crate::serve::engine::SharedScheduler;
use crate::serve::engine::tick::EngineCtx;
use crate::serve::metrics::ReplayHostBytes;
use crate::serve::radix::{ActiveJob, EngineSlot, RadixPrefixCache, RewindRingConfig};
use crate::{Array, Error, Result};
use std::sync::Arc;
use std::sync::atomic::Ordering;

pub(super) struct ReplayAnchor {
    ring: TurnRewindRing,
    // Only sealed planes need their previous GPU buffers. The other full-history planes are
    // append-only below the cursor, and SWA and recurrent state live in the host checkpoint.
    sealed: Option<NewKv>,
    mtp_len: Option<usize>,
    _host: ReplayHostBytes,
}

impl ReplayAnchor {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn capture(
        slot: &EngineSlot,
        tokens: &[u32],
        hidden: Option<&Array>,
        cfg: RewindRingConfig,
        sched: &SharedScheduler,
        model: &LlamaModel,
        generation_end: usize,
    ) -> Result<Self> {
        let cache = slot.cache.require_contiguous()?;
        if cache.len() != tokens.len() {
            return Err(Error::Internal(
                "reasoning rewind anchor does not match the KV cursor".into(),
            ));
        }
        let sealed = if !tokens.is_empty() && cache.config().quant.is_some_and(KvQuant::is_sealed) {
            check_replay_memory(model, cache, generation_end)?;
            let mut planes = cache.export_shared_layers_at(cache.len())?;
            for (i, plane) in planes.iter_mut().enumerate() {
                if cache.slot_layout(i).ring > 0
                    || !matches!(plane, Some((KvPlane::Sealed(_), KvPlane::Sealed(_))))
                {
                    *plane = None;
                }
            }
            planes.iter().any(Option::is_some).then_some(planes)
        } else {
            None
        };
        let budget_error =
            || Error::Unsupported("reasoning rewind snapshot exceeds its host budget".into());
        if hidden.is_some_and(|a| a.size().saturating_mul(a.dtype().size()) > MTP_LAST_HC_MAX_BYTES)
        {
            return Err(budget_error());
        }
        let cp = if cache.has_recurrent_state() || cache.has_swa_rings() {
            capture_turn_checkpoint(
                cache,
                tokens,
                hidden,
                cfg.arch_fingerprint,
                cfg.kv_quant_tag,
            )?
        } else {
            let layer_count = cache.linear.len();
            let mut cp = TurnCheckpoint {
                arch_fingerprint: cfg.arch_fingerprint,
                kv_quant_tag: cfg.kv_quant_tag,
                layer_count,
                layer_mask: 0,
                token_len: tokens.len(),
                mm_pos: cache.mm_prefix(tokens.len()),
                first_media_pos: cache.first_media_prefix(tokens.len()),
                prefix_hash: hash_tokens(tokens),
                tokens: Arc::from(tokens),
                host_bytes: 0,
                linear: vec![None; layer_count],
                qwen4_ple_conv: vec![None; layer_count],
                qwen4_prev_tokens: Vec::new(),
                inkling2_conv: vec![None; layer_count],
                mtp_last_hc: hidden.map(HostTensorBlob::capture).transpose()?,
            };
            cp.host_bytes = cp.compute_host_bytes();
            cp
        };
        let host = sched
            .metrics
            .reserve_replay(cp.host_bytes, cfg.max_host_bytes)
            .ok_or_else(budget_error)?;
        let mut ring = TurnRewindRing::new(1, cfg.max_host_bytes);
        if !matches!(
            ring.insert(Arc::new(cp), true),
            RingInsertOutcome::Inserted { .. }
        ) {
            return Err(budget_error());
        }
        Ok(Self {
            ring,
            sealed,
            mtp_len: slot.mtp_state.as_ref().map(MtpState::len),
            _host: host,
        })
    }
}

fn check_replay_memory(model: &LlamaModel, cache: &KvCache, context: usize) -> Result<()> {
    let cfg = cache.config();
    let prompt = cfg.chunk().unwrap_or(context).min(context);
    let estimate = model.kv_estimate(prompt, context, cfg, KvUse::MultiTurn);
    let live = usize::try_from(crate::alloc::live_bytes()).unwrap_or(0);
    check_memory(live.max(model.weight_bytes()), &estimate)?;
    Ok(())
}

pub(in crate::serve) fn finish_turn(
    ctx: &EngineCtx<'_>,
    radix: &mut RadixPrefixCache,
    slot: &mut EngineSlot,
    act: &mut ActiveJob,
    clock: u64,
) -> bool {
    let has_media = act.job.has_media();
    let Some(turn) = act
        .job
        .cache
        .reasoning
        .as_mut()
        .filter(|turn| turn.anchor.is_some())
    else {
        return false;
    };
    if act.job.cancelled.load(Ordering::Acquire) {
        return false;
    }
    let calls = act.tool_parser.completed_calls();
    let may_replay = act.job.cache_prompt
        && act.job.cache.loop_depth.is_none()
        && ctx.allow_prefix_reuse
        && slot.shifted_keep.is_none()
        && ctx.kv_cfg.window.is_none()
        && !has_media
        && turn.rewind.is_some();
    if may_replay
        && let Some(clean) = turn.clean_tokens(ctx.tok, calls)
        && let Some(anchor) = turn.anchor
        && clean.len() <= ctx.sched.ctx_size
        && clean.len() >= anchor
        && act.job.prompt_tokens.get(..anchor) == Some(&clean[..anchor])
        && let Some(snapshot) = turn.rewind.take()
        && (snapshot.sealed.is_none()
            || slot.cache.as_contiguous().is_some_and(|c| check_replay_memory(ctx.model, c, clean.len()).is_ok()))
        && !act.job.cancelled.load(Ordering::Acquire)
    {
        if install_clean_turn(
            ctx,
            radix,
            slot,
            snapshot,
            clean,
            anchor,
            act.job.req_id,
            clock,
        )
        .is_ok()
        {
            return true;
        }

        // A replay forward can fail after the rewind committed. Invalidate the modified
        // cache and all of its slot-local anchors before normal completion publishes anything.
        let capture = slot.cache.as_contiguous().is_some_and(|c| c.qwen4_capture_res_hc);
        if let Ok(mut fresh) = ctx.model.new_cache_with(ctx.kv_cfg) {
            fresh.set_radix_owner_id(ctx.sched.radix_owner_id());
            fresh.set_mtp_capture(capture);
            slot.cache = fresh.into();
        } else if let Some(c) = slot.cache.as_contiguous_mut() {
            c.poisoned = true;
        }
        slot.cached_tokens.clear();
        slot.system_anchor = None;
        slot.shared_anchor = None;
        slot.body_anchor = None;
        slot.prompt_anchor = None;
        slot.invalidate_rewind_ring(Some(ctx.sched));
        if let Some(mtp) = slot.mtp_state.as_mut() {
            mtp.clear();
        }
        slot.mtp_last_hc = None;
    }
    turn.rewind.take();
    turn.set_scope(&slot.lora.key);
    turn.remember(calls);
    false
}

#[allow(clippy::too_many_arguments)]
fn install_clean_turn(
    ctx: &EngineCtx<'_>,
    radix: &mut RadixPrefixCache,
    slot: &mut EngineSlot,
    snapshot: ReplayAnchor,
    clean: Vec<u32>,
    anchor: usize,
    req_id: u64,
    clock: u64,
) -> Result<()> {
    replay_delta(ctx, slot, snapshot, anchor, &clean[anchor..])?;
    let prefix = slot.cache.require_contiguous()?.export_shared_prefix()?;
    let mtp = slot
        .mtp_state
        .as_ref()
        .map(|state| (state.clone(), slot.mtp_last_hc.clone()));
    if let (Some(draft), Some(state)) = (ctx.spec.draft, slot.draft.as_mut()) {
        state.reset(draft, req_id);
    }
    slot.cached_tokens.clone_from(&clean);
    radix.insert(clean, prefix, mtp, clock, &slot.lora.key);
    let freed = slot
        .rewind_ring
        .prune_after_rewind(&slot.cached_tokens, anchor);
    ctx.sched.metrics.sub_rewind_bytes(freed as u64);
    slot.system_anchor = None;
    slot.shared_anchor = None;
    slot.body_anchor = None;
    slot.prompt_anchor = None;
    Ok(())
}

pub(super) fn replay_delta(
    ctx: &EngineCtx<'_>,
    slot: &mut EngineSlot,
    snapshot: ReplayAnchor,
    anchor: usize,
    delta: &[u32],
) -> Result<()> {
    let ReplayAnchor {
        ring,
        sealed,
        mtp_len,
        _host: host,
    } = snapshot;
    let cp = ring
        .pinned_anchor()
        .filter(|cp| cp.token_len == anchor)
        .ok_or_else(|| Error::Internal("reasoning rewind anchor is missing".into()))?;
    let restore_hidden = || {
        cp.mtp_last_hc
            .as_ref()
            .map(|blob| blob.restore(ctx.model.device))
            .transpose()
    };
    let hidden = if anchor == 0 {
        let mut cache = ctx.model.new_cache_with(ctx.kv_cfg)?;
        cache.set_radix_owner_id(ctx.sched.radix_owner_id());
        slot.cache = cache.into();
        restore_hidden()?
    } else {
        let cache = slot.cache.require_contiguous_mut()?;
        if let Some(sealed) = sealed {
            let mut live = cache.export_shared_layers_at(cache.len())?;
            for (plane, saved) in live.iter_mut().zip(sealed) {
                if saved.is_some() {
                    *plane = saved;
                }
            }
            // Replace the generated sealed planes before rewinding and writing the delta.
            // Committing zero tokens leaves the cursor and the live recurrent/SWA shapes intact.
            cache.commit(live, cache.linear.clone(), 0);
        }
        if cache.has_recurrent_state() || cache.has_swa_rings() {
            restore_checkpoint_into_cache(
                cache,
                cp,
                ctx.rewind_ring.arch_fingerprint,
                ctx.rewind_ring.kv_quant_tag,
                ctx.model.device,
            )
            .map_err(|err| {
                Error::Internal(format!("reasoning rewind snapshot rejected: {err:?}"))
            })?
        } else {
            cache.truncate_stateless(anchor)?;
            restore_hidden()?
        }
    };
    drop(ring);
    drop(host);
    let sidecar = ctx.spec.sidecar.is_some();
    slot.cache
        .require_contiguous_mut()?
        .set_mtp_capture(slot.mtp_state.is_some() || sidecar);
    slot.mtp_last_hc = hidden;
    if let Some(state) = slot.mtp_state.as_mut() {
        if let Some(len) = mtp_len.filter(|&len| len <= state.len()) {
            // Deep MTP blocks drop their carries on rewind and rebuild on the next admission.
            state.truncate(len);
        } else {
            state.clear();
            slot.mtp_last_hc = None;
        }
    }
    let _lora = slot.lora.override_guard();
    let mut position = anchor;
    for chunk in delta.chunks(ctx.chunk_policy.prefill_chunk.max(1)) {
        let hidden = {
            let cache = slot.cache.require_contiguous_mut()?;
            ctx.model.forward(chunk, cache, true)?;
            cache.take_mtp_hidden()
        };
        slot.mtp_last_hc = if sidecar {
            crate::serve::spec_sidecar::last_hidden(hidden, ctx.model.config.hidden_size, None)?
        } else {
            crate::serve::batch_prefill::advance_prefill_mtp(
                ctx.model,
                ctx.model.mtp_head(),
                slot,
                position,
                chunk,
                hidden,
            )?
        };
        let mut extra: Vec<_> = slot.mtp_state.iter().flat_map(MtpState::arrays).collect();
        extra.extend(slot.mtp_last_hc.iter());
        slot.cache.require_contiguous()?.eval_arrays(&extra)?;
        position += chunk.len();
    }
    Ok(())
}
