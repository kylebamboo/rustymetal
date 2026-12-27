//! Option A single shared GPU coordinator loop for the multi-model router.
//!
//! One GPU owner thread steps every loaded model in two phases:
//! 1. **Decode-first pass** (deficit WRR across models with decode-ready slots, suppressing
//!    piggybacked prefill whenever a sibling model also has decode work).
//! 2. **Prefill / embed / rerank pass** (deficit WRR across models with pending prefill or queued
//!    embed/rerank work; the selected model runs at most one embed + one rerank job and one
//!    `prefill_chunk`). A model that piggybacked a prefill chunk in phase 1 gets no second chunk
//!    here, but its siblings stay eligible, and its own embed/rerank jobs still run.
//!
//! Embed/rerank jobs stay in the model's scheduler queue (where the per-model queue limit and the
//! reported queue depth count them) until the cycle that runs them.
//!
//! Every per-model GPU step is wrapped in `catch_unwind` so a panic or fatal error isolates
//! only that model (`ModelState::Unhealthy`) while all other models keep serving.

use super::profile::{CoopChunkPolicy, ServeProfilePolicy};
use super::chat::default_stop_token_ids;
use super::engine::SharedScheduler;
use super::engine::tick::{
    EngineCtx, EngineState, drain_disk_spills, fail_active_slots, has_queued_aux, pop_aux_jobs,
    pop_work_nonblocking, run_admit_phase, run_aux_jobs, step_decode_pass, step_one_prefill,
};
use super::router::{ControlCmd, DrainReason, LoadedBundle, LoadedHandle, ModelHandle, Router};
use super::spec::{SpecConfig, SpecCtx};
use crate::kvcache::KvCacheConfig;
use crate::nn::LlamaModel;
use crate::random::{DryBreakers, default_dry_breakers, dry_breakers_from_tokenizer};
use crate::tokenizer::Tokenizer;
use crate::Result;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::time::{Duration, Instant};

const IDLE_WAIT: Duration = Duration::from_millis(25);

/// Immutable per-model parameters computed once when a model attaches to the coordinator.
struct RuntimeStatic {
    kv_cfg: KvCacheConfig,
    chunk_policy: CoopChunkPolicy,
    profile_policy: ServeProfilePolicy,
    stop_ids: Vec<u32>,
    default_breakers: DryBreakers,
    allow_prefix_reuse: bool,
    allow_spec_lookup: bool,
    is_recurrent_model: bool,
    rewind_ring: super::radix::RewindRingConfig,
    mtp_draft_k: usize,
    mtp_draft_p_min: f32,
    mtp_min_accept: f32,
    pruned_draft_head: Option<Arc<crate::mtp::PrunedDraftHead>>,
    spec_cfg: SpecConfig,
    sidecar: Option<Arc<crate::mtp::sidecar::SidecarDraftHead>>,
}

/// Owned GPU-thread runtime for one loaded model.
struct ModelRuntime {
    model: LlamaModel,
    draft: Option<LlamaModel>,
    tok: Arc<Tokenizer>,
    sched: Arc<SharedScheduler>,
    meta: RuntimeStatic,
    state: EngineState,
    t1_thresholds: crate::T1Thresholds,
}

impl ModelRuntime {
    fn from_bundle(bundle: LoadedBundle) -> Result<Self> {
        let cfg = &bundle.serve_config;
        let t1_thresholds = cfg.t1_thresholds;
        let _thresholds = crate::T1ThresholdsGuard::new(t1_thresholds)?;
        let mut kv_cfg = bundle.kv_config;
        let prefill_chunk = cfg.prefill_chunk.max(1);
        kv_cfg.prefill_chunk = kv_cfg.prefill_chunk.or(Some(prefill_chunk));
        let mtp_draft_k = if cfg.paged_kv || bundle.draft.is_some() || bundle.sidecar.is_some() || cfg.fuse_adapter.is_some() {
            0
        } else {
            bundle.model.effective_mtp_draft_k(cfg.mtp_draft_k)
        };
        let (chunk_policy, profile_policy) = CoopChunkPolicy::for_model(
            &bundle.model,
            bundle.sched.num_slots,
            bundle.sched.ctx_size,
            kv_cfg,
            prefill_chunk,
            cfg.profile,
            cfg.coop_prefill_chunk,
        );
        let stop_ids = default_stop_token_ids(&bundle.tok);
        let default_breakers = dry_breakers_from_tokenizer(&bundle.tok, &default_dry_breakers())?;
        let allow_prefix_reuse = kv_cfg.window.is_none()
            && !matches!(bundle.model.config.rope_scaling, crate::rope::Scaling::Dynamic { .. });
        // Nemotron-H keeps no per-step recurrent snapshots: no rewinding speculative verify
        let allow_spec_lookup = allow_prefix_reuse && bundle.model.arch_caps().spec.supports_spec_verify;
        let is_recurrent_model = profile_policy.is_recurrent_model;
        let (rw_slots, rw_mib) = bundle.sched.rewind_options();
        let rewind_ring = super::radix::RewindRingConfig::for_model(
            rw_slots, rw_mib, allow_prefix_reuse, &bundle.model, &kv_cfg,
        );
        let meta = RuntimeStatic {
            kv_cfg,
            chunk_policy,
            profile_policy,
            stop_ids,
            default_breakers,
            allow_prefix_reuse,
            allow_spec_lookup,
            is_recurrent_model,
            rewind_ring,
            mtp_draft_k,
            mtp_draft_p_min: cfg.mtp_draft_p_min,
            mtp_min_accept: cfg.mtp_min_accept,
            pruned_draft_head: bundle.pruned_draft_head,
            spec_cfg: cfg.spec,
            sidecar: bundle.sidecar,
        };
        let state = {
            let ctx = build_ctx(&bundle.model, bundle.draft.as_ref(), &bundle.tok, &bundle.sched, &meta);
            EngineState::new(&ctx)?
        };
        Ok(ModelRuntime {
            model: bundle.model,
            draft: bundle.draft,
            tok: bundle.tok,
            sched: bundle.sched,
            meta,
            state,
            t1_thresholds,
        })
    }
}

fn build_ctx<'a>(
    model: &'a LlamaModel,
    draft: Option<&'a LlamaModel>,
    tok: &'a Tokenizer,
    sched: &'a Arc<SharedScheduler>,
    meta: &'a RuntimeStatic,
) -> EngineCtx<'a> {
    EngineCtx {
        model,
        tok,
        sched,
        kv_cfg: meta.kv_cfg,
        chunk_policy: meta.chunk_policy,
        profile_policy: meta.profile_policy,
        stop_ids: meta.stop_ids.clone(),
        default_breakers: meta.default_breakers.clone(),
        allow_prefix_reuse: meta.allow_prefix_reuse,
        allow_spec_lookup: meta.allow_spec_lookup,
        is_recurrent_model: meta.is_recurrent_model,
        rewind_ring: meta.rewind_ring,
        mtp_draft_k: meta.mtp_draft_k,
        mtp_draft_p_min: meta.mtp_draft_p_min,
        mtp_min_accept: meta.mtp_min_accept,
        pruned_draft_head: meta.pruned_draft_head.as_deref(),
        spec: SpecCtx {
            draft,
            sidecar: meta.sidecar.as_deref(),
            min_accept: meta.mtp_min_accept,
            cfg: meta.spec_cfg,
            counters: sched.spec_counters_ref(),
            target_vocab: model.config.vocab_size,
            media_placeholder: crate::vision::media::draft_placeholder(model, draft),
        },
    }
}

/// Per-model slot in the coordinator table.
struct CoordSlot {
    handle: Arc<ModelHandle>,
    runtime: Option<ModelRuntime>,
    draining: Option<DrainReason>,
    decode_deficit: i64,
    prefill_deficit: i64,
    /// Exponentially weighted milliseconds per prefilled prompt token (`None` = no sample yet).
    ewma_ms_per_tok: Option<f64>,
}

impl CoordSlot {
    fn weight(&self) -> i64 {
        i64::from(self.handle.cfg.weight.max(1))
    }

    fn is_live(&self) -> bool {
        self.runtime.is_some()
    }

    fn has_decode_work(&self) -> bool {
        self.runtime.as_ref().is_some_and(|rt| rt.state.has_decode_ready())
    }

    /// Phase 2 work: a pending prefill (unless this model already piggybacked one this cycle) or
    /// a queued embed/rerank job.
    fn has_phase2_work(&self, allow_prefill: bool) -> bool {
        self.runtime
            .as_ref()
            .is_some_and(|rt| (allow_prefill && rt.state.has_prefill_pending()) || has_queued_aux(&rt.sched))
    }

    fn has_any_work(&self) -> bool {
        let Some(rt) = self.runtime.as_ref() else {
            return false;
        };
        rt.state.has_active_slots() || (self.draining.is_none() && rt.sched.has_queued_work())
    }
}

fn panic_payload_msg(payload: Box<dyn std::any::Any + Send>) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "model panicked during GPU step".into()
    }
}

/// Execute `f` on `slot`'s runtime with panic/error isolation: any panic marks ONLY this model
/// `Unhealthy`, fails its active & queued requests with 503, drops its weights/KV, and returns `false`.
fn isolate_step(router: &Router, slot: &mut CoordSlot, f: impl FnOnce(&mut ModelRuntime)) -> bool {
    let alias = slot.handle.alias().to_string();
    let res = catch_unwind(AssertUnwindSafe(|| {
        let Some(rt) = slot.runtime.as_mut() else { return Ok(()); };
        let _thresholds = crate::T1ThresholdsGuard::new(rt.t1_thresholds)?;
        router.run_step_hook(&alias);
        f(rt);
        Ok::<(), crate::Error>(())
    }));
    let res = res.map_err(panic_payload_msg).and_then(|step| step.map_err(|error| error.to_string()));
    match res {
        Ok(()) => true,
        Err(reason) => {
            eprintln!("rustymetal router: isolating failure in model {alias:?}: {reason}");
            let msg = format!("model {alias:?} became unhealthy: {reason}");
            if let Some(mut rt) = slot.runtime.take() {
                fail_active_slots(&rt.sched, &mut rt.state, 503, &msg);
                rt.sched.fail_queued_jobs(503, &msg, true);
                drop(rt);
            }
            slot.draining = None;
            slot.decode_deficit = 0;
            slot.prefill_deficit = 0;
            slot.ewma_ms_per_tok = None;
            slot.handle.set_unhealthy(reason);
            crate::alloc::clear_cache();
            false
        }
    }
}

/// Pick the next active index under deficit weighted round-robin (WRR).
fn pick_wrr(
    slots: &mut [CoordSlot],
    is_eligible: impl Fn(usize, &CoordSlot) -> bool,
    is_decode: bool,
) -> Option<usize> {
    let mut any = false;
    let mut best_pos: Option<(usize, i64)> = None;
    for (i, s) in slots.iter_mut().enumerate() {
        let eligible = is_eligible(i, s);
        let def = if is_decode { &mut s.decode_deficit } else { &mut s.prefill_deficit };
        if !eligible {
            *def = 0;
            continue;
        }
        any = true;
        if *def > 0 && best_pos.is_none_or(|(_, d)| *def > d) {
            best_pos = Some((i, *def));
        }
    }
    if !any {
        return None;
    }
    if best_pos.is_none() {
        for (i, s) in slots.iter_mut().enumerate() {
            if !is_eligible(i, s) {
                continue;
            }
            let w = s.weight();
            let def = if is_decode { &mut s.decode_deficit } else { &mut s.prefill_deficit };
            *def += w;
            if best_pos.is_none_or(|(_, d)| *def > d) {
                best_pos = Some((i, *def));
            }
        }
    }
    let (idx, _) = best_pos?;
    let def = if is_decode { &mut slots[idx].decode_deficit } else { &mut slots[idx].prefill_deficit };
    *def -= 1;
    Some(idx)
}

/// Power-of-2 token ladder for time-budgeted prefill chunks: quantizing **down** keeps the
/// size-class count fixed so the buffer pool keeps reusing one chunk's buffers.
const PREFILL_CHUNK_LADDER: [usize; 6] = [64, 128, 256, 512, 1024, 2048];
/// Smallest ladder chunk (a budget can never shrink a chunk below 64 tokens).
const PREFILL_CHUNK_FLOOR: usize = PREFILL_CHUNK_LADDER[0];
/// Cold-start chunk cap used before any per-token pace sample exists.
const PREFILL_COLD_START_CHUNK: usize = 512;
/// Weight of the newest per-token pace sample in the EWMA.
const PREFILL_EWMA_ALPHA: f64 = 0.25;

/// Largest ladder value `<= raw`, or [`PREFILL_CHUNK_FLOOR`].
fn quantize_chunk_down(raw: f64) -> usize {
    PREFILL_CHUNK_LADDER.iter().rev().copied().find(|&v| raw >= v as f64).unwrap_or(PREFILL_CHUNK_FLOOR)
}

/// Chunk cap for the next Phase-2 prefill when `budget_ms` is configured and a sibling model has
/// decode work. `None` budget, or a non-finite/non-positive pace, leaves the policy chunk
/// untouched (the baseline path); no pace sample yet (cold start) caps at `512.min(policy_chunk)`.
/// Otherwise the budget is divided by the pace, floored to a whole token and quantized down to the
/// power-of-2 ladder. The result never exceeds `policy_chunk`, so it stays within the memory
/// ceiling and configured `prefill_chunk`.
fn budgeted_prefill_chunk(policy_chunk: usize, budget_ms: Option<u64>, ewma_ms_per_tok: Option<f64>) -> usize {
    let Some(budget_ms) = budget_ms else {
        return policy_chunk;
    };
    let ladder_chunk = match ewma_ms_per_tok {
        None => PREFILL_COLD_START_CHUNK,
        Some(pace) if !pace.is_finite() || pace <= 0.0 => return policy_chunk,
        Some(pace) => quantize_chunk_down((budget_ms as f64 / pace).floor()),
    };
    policy_chunk.min(ladder_chunk)
}

/// Fold one timed prefill chunk (`tokens` prefilled in `elapsed_ms`) into the per-model pace
/// EWMA (`alpha = 0.25`). A zero-token chunk or invalid timing sample leaves `prev` unchanged.
fn update_prefill_ewma(prev: Option<f64>, tokens: usize, elapsed_ms: f64) -> Option<f64> {
    if tokens == 0 || !elapsed_ms.is_finite() || elapsed_ms <= 0.0 {
        return prev;
    }
    let sample = elapsed_ms / tokens as f64;
    match prev.filter(|p| p.is_finite() && *p > 0.0) {
        Some(p) => Some(PREFILL_EWMA_ALPHA * sample + (1.0 - PREFILL_EWMA_ALPHA) * p),
        None => Some(sample),
    }
}

/// Run the single shared GPU coordinator loop on the calling thread until `router.is_shutdown()`.
/// `on_attached` runs once every startup-preloaded model is attached (`Ready`), before the first
/// step: the server reports itself ready from there, so a request sent at that moment finds its
/// model loaded instead of refused as "not loaded".
pub(super) fn run_router_loop(
    router: &Arc<Router>,
    initial_bundles: Vec<(String, LoadedBundle)>,
    on_attached: impl FnOnce(),
) -> Result<()> {
    let _stopped = StoppedGuard(router);
    let mut slots: Vec<CoordSlot> = router
        .handles()
        .into_iter()
        .map(|handle| CoordSlot {
            handle,
            runtime: None,
            draining: None,
            decode_deficit: 0,
            prefill_deficit: 0,
            ewma_ms_per_tok: None,
        })
        .collect();

    // Attach any startup-preloaded models.
    for (alias, bundle) in initial_bundles {
        if let Some(slot) = slots.iter_mut().find(|s| s.handle.alias() == alias) {
            attach_bundle(slot, bundle, None)?;
        }
    }
    on_attached();

    let mut wake_seq = 0u64;
    while !router.is_shutdown() {
        // 1. Drain lifecycle control commands (AttachLoaded / StartDrain).
        for cmd in router.drain_ctrl() {
            handle_ctrl(&mut slots, cmd);
        }

        // 2. Check if any Draining model has finished draining its active slots.
        finalize_drained(&mut slots);

        // 3. Wait if no model has queued or active work.
        let any_work = slots.iter().any(CoordSlot::has_any_work);
        if !any_work {
            // An idle router must not park the multi-GiB prefill scratch.
            crate::alloc::clear_prefill_scratch();
            let wait = slots.iter()
                .filter(|slot| slot.is_live() && slot.draining.is_none())
                .filter_map(|slot| slot.runtime.as_ref()?.sched.background_retry())
                .min()
                .map_or(IDLE_WAIT, |at| at.saturating_duration_since(Instant::now()).min(IDLE_WAIT));
            router.wait_for_wake(&mut wake_seq, wait);
            continue;
        }

        // 4. Phase 0: pop queued generation jobs / slot ops, admit idle slots, and context-shift
        //    full slots on every live model (every cycle, not only when something was admitted:
        //    a long generation outgrows ctx_size with no new requests arriving).
        for slot in &mut slots {
            if !slot.is_live() {
                continue;
            }
            let allow_admit = slot.draining.is_none();
            isolate_step(router, slot, |rt| {
                if let Ok(work) = pop_work_nonblocking(&rt.sched, &rt.state.slots, allow_admit)
                    && (!work.admit.is_empty() || !work.slot_ops.is_empty())
                {
                    let ctx = build_ctx(&rt.model, rt.draft.as_ref(), &rt.tok, &rt.sched, &rt.meta);
                    run_admit_phase(&ctx, &mut rt.state, work.slot_ops, work.admit);
                }
                super::ctx_shift::shift_full_slots(
                    &rt.model, rt.sched.ctx_size, rt.sched.persist(), Some(&rt.sched), &mut rt.state.slots,
                );
            });
        }

        // 5. Phase 1: DECODE-FIRST PASS (deficit WRR across models with decode-ready slots).
        //    While any model still has a prefill pending, pin the resident exact-attention
        //    scratch so decode cannot release what the next Phase-2 chunk reuses; the guard
        //    drops at the end of the block (even on unwind) and before Phase 2 runs.
        let mut piggybacked: Option<usize> = None;
        {
            let any_prefill_pending =
                slots.iter().any(|s| s.runtime.as_ref().is_some_and(|rt| rt.state.has_prefill_pending()));
            let _pin = any_prefill_pending.then(crate::alloc::pin_prefill_scratch);
            let decode_models = slots.iter().filter(|s| s.has_decode_work()).count();
            if let Some(idx) = pick_wrr(&mut slots, |_, s| s.has_decode_work(), true) {
                let allow_piggyback = decode_models == 1;
                let slot = &mut slots[idx];
                slot.handle.touch_active();
                isolate_step(router, slot, |rt| {
                    let ctx = build_ctx(&rt.model, rt.draft.as_ref(), &rt.tok, &rt.sched, &rt.meta);
                    if step_decode_pass(&ctx, &mut rt.state, allow_piggyback) {
                        piggybacked = Some(idx);
                    }
                    drain_disk_spills(&ctx, &mut rt.state);
                });
            }
        }

        // 6. Phase 2: PREFILL / EMBED / RERANK PASS. Only the model that piggybacked a prefill
        //    chunk in phase 1 is denied a second chunk; every model's embed/rerank jobs stay
        //    eligible so a steady prefill stream cannot starve them. The opt-in prefill time
        //    budget caps the chunk only while a sibling model still has decode work.
        if let Some(idx) = pick_wrr(&mut slots, |i, s| s.has_phase2_work(piggybacked != Some(i)), false) {
            let allow_prefill = piggybacked != Some(idx);
            let sibling_decoding = slots.iter().enumerate().any(|(i, s)| i != idx && s.has_decode_work());
            let slot = &mut slots[idx];
            slot.handle.touch_active();
            let budget_ms = sibling_decoding.then_some(router.cfg.prefill_time_budget_ms).flatten();
            let ewma = slot.ewma_ms_per_tok;
            let mut sample: Option<(usize, f64)> = None;
            let ok = isolate_step(router, slot, |rt| {
                let ctx = build_ctx(&rt.model, rt.draft.as_ref(), &rt.tok, &rt.sched, &rt.meta);
                let (embed, rerank) = pop_aux_jobs(&rt.sched);
                run_aux_jobs(&ctx, &mut rt.state, embed, rerank);
                if allow_prefill && rt.state.has_prefill_pending() {
                    let max_chunk = budget_ms.map(|ms| {
                        let policy = ctx.chunk_policy.chunk_for_slots(&rt.state.slots, ctx.sched.pending_len());
                        budgeted_prefill_chunk(policy, Some(ms), ewma)
                    });
                    let started = Instant::now();
                    let tokens = step_one_prefill(&ctx, &mut rt.state, max_chunk);
                    let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
                    sample = Some((tokens, elapsed_ms));
                }
                drain_disk_spills(&ctx, &mut rt.state);
            });
            if ok && let Some((tokens, elapsed_ms)) = sample {
                slot.ewma_ms_per_tok = update_prefill_ewma(slot.ewma_ms_per_tok, tokens, elapsed_ms);
            }
        }

        // 7. Re-check draining models immediately after stepping.
        finalize_drained(&mut slots);
    }

    // Graceful shutdown: fail remaining active slots and drop all loaded runtimes.
    for slot in &mut slots {
        if let Some(mut rt) = slot.runtime.take() {
            fail_active_slots(&rt.sched, &mut rt.state, 503, "server is shutting down");
            rt.sched.signal_shutdown();
        }
        slot.handle.set_unloaded();
    }
    crate::alloc::clear_prefill_scratch();
    crate::alloc::clear_cache();
    Ok(())
}

/// Marks the coordinator stopped when [`run_router_loop`] returns (normally, by error or by
/// panic) and answers every attach still queued, so no loader waits on a loop that is gone.
struct StoppedGuard<'a>(&'a Router);

impl Drop for StoppedGuard<'_> {
    fn drop(&mut self) {
        self.0.mark_coordinator_stopped();
        for cmd in self.0.drain_ctrl() {
            if let ControlCmd::AttachLoaded { reply, .. } = cmd {
                let _ = reply.send(Err("server is shutting down".into()));
            }
        }
    }
}

/// Attach a loaded bundle. `ticket` is the load's attach ticket ([`ModelHandle::try_set_ready`]):
/// a load whose wait already timed out (or was cancelled) is refused and its weights dropped here,
/// so a late attach can neither resurrect an `Unhealthy` model nor exceed its released memory.
/// `None` (startup preloads) attaches unconditionally.
fn attach_bundle(slot: &mut CoordSlot, bundle: LoadedBundle, ticket: Option<u64>) -> Result<()> {
    // Materialize any deferred GPU norm-init arrays on the coordinator thread.
    if !bundle.norm_fixes.is_empty() {
        let refs: Vec<&crate::Array> = bundle.norm_fixes.iter().map(|(_, a)| a).collect();
        crate::eval(&refs)?;
    }
    let mem = bundle.memory_bytes;
    let lh = LoadedHandle {
        sched: Arc::clone(&bundle.sched),
        tok: Arc::clone(&bundle.tok),
    };
    let rt = ModelRuntime::from_bundle(bundle)?;
    let attached = match ticket {
        Some(t) => slot.handle.try_set_ready(t, lh, mem),
        None => {
            slot.handle.set_ready(lh, mem);
            true
        }
    };
    if !attached {
        drop(rt);
        crate::alloc::clear_cache();
        return Err(crate::Error::Internal(format!(
            "model {:?}: attach cancelled (the load timed out or the server is shutting down)",
            slot.handle.alias()
        )));
    }
    slot.runtime = Some(rt);
    slot.draining = None;
    slot.decode_deficit = 0;
    slot.prefill_deficit = 0;
    slot.ewma_ms_per_tok = None;
    Ok(())
}

fn handle_ctrl(slots: &mut [CoordSlot], cmd: ControlCmd) {
    match cmd {
        ControlCmd::AttachLoaded { alias, bundle, ticket, reply } => {
            let Some(slot) = slots.iter_mut().find(|s| s.handle.alias() == alias) else {
                let _ = reply.send(Err(format!("unknown model {alias:?}")));
                return;
            };
            let res = catch_unwind(AssertUnwindSafe(|| attach_bundle(slot, *bundle, Some(ticket))));
            match res {
                Ok(Ok(())) => {
                    let _ = reply.send(Ok(()));
                }
                Ok(Err(e)) => {
                    let _ = reply.send(Err(e.to_string()));
                }
                Err(p) => {
                    let _ = reply.send(Err(panic_payload_msg(p)));
                }
            }
        }
        ControlCmd::StartDrain { alias, reason } => {
            if let Some(slot) = slots.iter_mut().find(|s| s.handle.alias() == alias) {
                slot.draining = Some(reason);
                if let Some(rt) = slot.runtime.as_mut() {
                    // Refuse new jobs from here on (a draining model never pops its queue, so an
                    // accepted job would wait forever); a reload builds a fresh scheduler.
                    rt.sched.fail_queued_jobs(503, &format!("model {alias:?} is unloading"), true);
                }
            }
        }
    }
}

fn finalize_drained(slots: &mut [CoordSlot]) {
    for slot in slots {
        if slot.draining.is_none() {
            continue;
        }
        let still_busy = slot.runtime.as_ref().is_some_and(|rt| rt.state.has_active_slots());
        if !still_busy {
            if let Some(rt) = slot.runtime.take() {
                // The queue refuses new jobs since the drain started; answer anything still in it.
                let msg = format!("model {:?} is unloading", slot.handle.alias());
                rt.sched.fail_queued_jobs(503, &msg, true);
                drop(rt);
                crate::alloc::clear_cache();
            }
            slot.draining = None;
            slot.decode_deficit = 0;
            slot.prefill_deficit = 0;
            slot.ewma_ms_per_tok = None;
            slot.handle.set_unloaded();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::serve::ServeConfig;
    use crate::serve::router::{ModelEntryConfig, RouterConfig};

    #[test]
    fn wrr_respects_configured_weights() {
        let mut a_cfg = ModelEntryConfig::from_serve("a", None, ServeConfig::default());
        a_cfg.weight = 3;
        let mut b_cfg = ModelEntryConfig::from_serve("b", None, ServeConfig::default());
        b_cfg.weight = 1;
        let router = Router::new(RouterConfig::default(), vec![a_cfg, b_cfg]);
        let mut slots: Vec<CoordSlot> = router
            .handles()
            .into_iter()
            .map(|handle| CoordSlot {
                handle,
                runtime: None,
                draining: None,
                decode_deficit: 0,
                prefill_deficit: 0,
                ewma_ms_per_tok: None,
            })
            .collect();
        let (mut ca, mut cb) = (0usize, 0usize);
        for _ in 0..40 {
            let idx = pick_wrr(&mut slots, |_, _| true, true).unwrap();
            if idx == 0 {
                ca += 1;
            } else {
                cb += 1;
            }
        }
        assert_eq!((ca, cb), (30, 10));
    }

    #[test]
    fn prefill_chunk_ladder_quantizes_down_with_floor_and_cold_start() {
        assert_eq!(PREFILL_CHUNK_LADDER, [64, 128, 256, 512, 1024, 2048]);
        assert_eq!(PREFILL_CHUNK_FLOOR, 64);
        // No budget configured: the policy chunk is untouched.
        assert_eq!(budgeted_prefill_chunk(2048, None, Some(1.0)), 2048);
        assert_eq!(budgeted_prefill_chunk(317, None, None), 317);
        // Cold start (no pace sample yet): 512 capped by the policy chunk.
        assert_eq!(budgeted_prefill_chunk(2048, Some(40), None), 512);
        assert_eq!(budgeted_prefill_chunk(256, Some(40), None), 256);
        // Invalid pace samples fall back to the policy chunk, never to a tiny chunk.
        for pace in [f64::NAN, 0.0, -1.0, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(budgeted_prefill_chunk(2048, Some(40), Some(pace)), 2048, "pace {pace}");
        }
        // 40 ms budget against various paces, quantized DOWN to the ladder.
        for (pace, want) in [
            (100.0, 64),      // raw 0 -> floor 64
            (0.8, 64),        // raw 50 -> floor 64
            (0.5, 64),        // raw 80 -> 64
            (0.25, 128),      // raw 160 -> 128
            (0.1, 256),       // raw 400 -> 256
            (0.05, 512),      // raw 800 -> 512
            (0.02, 1024),     // raw 2000 -> 1024
            (0.01, 2048),     // raw 4000 -> 2048
            (0.001, 2048),    // clamped at the top of the ladder
        ] {
            assert_eq!(budgeted_prefill_chunk(4096, Some(40), Some(pace)), want, "pace {pace}");
            assert!(PREFILL_CHUNK_LADDER.contains(&want));
        }
        // Monotonic in the budget; never exceeds the policy chunk (memory ceiling / chunk cap).
        let mut last = 0;
        for ms in [0, 1, 5, 10, 20, 40, 80, 160, 320, 640, 1280] {
            let c = budgeted_prefill_chunk(4096, Some(ms), Some(0.05));
            assert!(c >= last && PREFILL_CHUNK_LADDER.contains(&c), "ms {ms}: {c} after {last}");
            assert!(c <= 4096);
            last = c;
        }
        for policy in [17, 64, 100, 200, 512, 1024, 2048] {
            for ms in [1, 40, 10_000] {
                let c = budgeted_prefill_chunk(policy, Some(ms), Some(0.05));
                assert!(c <= policy, "policy {policy}, ms {ms}: {c}");
                assert!(c >= 64.min(policy));
            }
        }
    }

    #[test]
    fn prefill_ewma_tracks_pace_with_alpha_quarter() {
        assert_eq!(PREFILL_EWMA_ALPHA, 0.25);
        assert_eq!(PREFILL_COLD_START_CHUNK, 512);
        // First valid sample initializes the estimate directly.
        assert_eq!(update_prefill_ewma(None, 100, 200.0), Some(2.0));
        // Then alpha 0.25 on the newest sample: 0.25 * (200 / 50) + 0.75 * 2.0 = 2.5.
        assert_eq!(update_prefill_ewma(Some(2.0), 50, 200.0), Some(2.5));
        // A zero-token chunk or invalid timing leaves the estimate unchanged.
        for elapsed in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert_eq!(update_prefill_ewma(Some(2.0), 10, elapsed), Some(2.0), "elapsed {elapsed}");
        }
        assert_eq!(update_prefill_ewma(Some(2.0), 0, 100.0), Some(2.0));
        assert_eq!(update_prefill_ewma(None, 0, 100.0), None);
        // A corrupt stored estimate is replaced by the fresh sample.
        for prev in [f64::NAN, 0.0, -2.0, f64::INFINITY] {
            assert_eq!(update_prefill_ewma(Some(prev), 10, 100.0), Some(10.0), "prev {prev}");
        }
        // End-to-end: a measured chunk feeds the next chunk's ladder cap.
        let pace = update_prefill_ewma(None, 64, 64.0).unwrap();
        assert_eq!(budgeted_prefill_chunk(2048, Some(40), Some(pace)), 64);
        let pace = update_prefill_ewma(Some(pace), 64, 640.0);
        assert_eq!(budgeted_prefill_chunk(2048, Some(40), pace), 64);
    }
}
