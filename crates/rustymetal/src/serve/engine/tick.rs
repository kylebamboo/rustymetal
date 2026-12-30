//! The per-tick scheduler loop behind [`run_engine_loop`]: pop queued work, admit jobs onto slots,
//! serve embed/rerank requests, then step active slots (batched decode + one fallback prefill).

use super::admit::admit_jobs;
use super::{GenerationJob, JobEvent, SharedScheduler};
use crate::grammar::VocabByteTrie;
use crate::kvcache::{KvCache, KvCacheConfig};
use crate::nn::LlamaModel;
use crate::random::{DryBreakers, default_dry_breakers, dry_breakers_from_tokenizer};
use crate::serve::profile::{CoopChunkPolicy, ServeProfile, ServeProfilePolicy};
use crate::serve::chat::default_stop_token_ids;
use crate::serve::embed::{EmbedJob, RerankJob};
use crate::serve::spec::{SlotDraftState, SpecConfig, SpecCtx};
use crate::serve::radix::{
    ActiveJob, EngineSlot, RadixPrefixCache, RewindRingConfig, SlotRewindRing, cancel_active_slot,
    step_slot,
};
use crate::tokenizer::Tokenizer;
use crate::{Error, Result};
use std::sync::Arc;
use std::sync::atomic::Ordering;

/// Startup-resolved, read-only inputs shared by every phase of the loop.
pub(in crate::serve) struct EngineCtx<'a> {
    pub(in crate::serve) model: &'a LlamaModel,
    pub(in crate::serve) tok: &'a Tokenizer,
    pub(in crate::serve) sched: &'a Arc<SharedScheduler>,
    pub(in crate::serve) kv_cfg: KvCacheConfig,
    pub(in crate::serve) chunk_policy: CoopChunkPolicy,
    pub(in crate::serve) profile_policy: ServeProfilePolicy,
    pub(in crate::serve) stop_ids: Vec<u32>,
    pub(in crate::serve) default_breakers: DryBreakers,
    pub(in crate::serve) allow_prefix_reuse: bool,
    pub(in crate::serve) allow_spec_lookup: bool,
    pub(in crate::serve) is_recurrent_model: bool,
    pub(in crate::serve) rewind_ring: RewindRingConfig,
    pub(in crate::serve) mtp_draft_k: usize,
    pub(in crate::serve) mtp_draft_p_min: f32,
    pub(in crate::serve) mtp_min_accept: f32,
    pub(in crate::serve) pruned_draft_head: Option<&'a crate::mtp::PrunedDraftHead>,
    pub(in crate::serve) spec: SpecCtx<'a>,
}

/// Mutable scheduler state carried across ticks.
pub(in crate::serve) struct EngineState {
    pub(in crate::serve) radix: RadixPrefixCache,
    pub(in crate::serve) paged: Option<crate::serve::paged::PagedEngineState>,
    pub(in crate::serve) clock: u64,
    pub(in crate::serve) slots: Vec<EngineSlot>,
    pub(in crate::serve) rerank_cache: Option<KvCache>,
    pub(in crate::serve) vocab_trie: Option<VocabByteTrie>,
    /// `--cache-disk` persistent prompt cache.
    pub(in crate::serve) disk: Option<crate::serve::disk_cache::DiskPromptCache>,
}

/// Jobs popped from the shared queue for one tick.
pub(in crate::serve) struct TickWork {
    pub(in crate::serve) admit: Vec<(GenerationJob, std::time::Instant)>,
    pub(in crate::serve) embed: Vec<EmbedJob>,
    pub(in crate::serve) rerank: Vec<RerankJob>,
    pub(in crate::serve) slot_ops: Vec<crate::serve::slot_store::SlotOp>,
}

/// Run the cooperative multi-slot GPU scheduler loop on the calling thread until shutdown.
#[allow(clippy::too_many_arguments)]
pub fn run_engine_loop(
    model: &LlamaModel, tok: &Tokenizer, sched: &Arc<SharedScheduler>, kv_cfg: KvCacheConfig,
    prefill_chunk: usize, profile: ServeProfile,
    coop_prefill_chunk: Option<usize>, mtp_draft_k: usize, mtp_draft_p_min: f32, mtp_min_accept: f32,
    draft: Option<&LlamaModel>, spec_cfg: SpecConfig,
) -> Result<()> {
    run_engine_loop_with_pruned_head(
        model, tok, sched, kv_cfg, prefill_chunk, profile, coop_prefill_chunk, mtp_draft_k,
        mtp_draft_p_min, mtp_min_accept, None, draft, None, spec_cfg,
    )
}

#[allow(clippy::too_many_arguments)]
pub(in crate::serve) fn run_engine_loop_with_pruned_head(
    model: &LlamaModel, tok: &Tokenizer, sched: &Arc<SharedScheduler>, kv_cfg: KvCacheConfig,
    prefill_chunk: usize, profile: ServeProfile,
    coop_prefill_chunk: Option<usize>, mtp_draft_k: usize, mtp_draft_p_min: f32, mtp_min_accept: f32,
    pruned_draft_head: Option<&crate::mtp::PrunedDraftHead>,
    draft: Option<&LlamaModel>, sidecar: Option<&crate::mtp::sidecar::SidecarDraftHead>, spec_cfg: SpecConfig,
) -> Result<()> {
    let mut ctx = EngineCtx::new(
        model, tok, sched, kv_cfg, prefill_chunk, profile, coop_prefill_chunk, mtp_draft_k, mtp_draft_p_min, mtp_min_accept,
    )?;
    ctx.pruned_draft_head = pruned_draft_head;
    ctx.spec.draft = draft;
    ctx.spec.sidecar = sidecar;
    ctx.spec.cfg = spec_cfg;
    ctx.spec.media_placeholder = crate::vision::media::draft_placeholder(model, draft);
    if draft.is_some() {
        eprintln!(
            "rustymetal serve speculative: draft model (draft_max={}, draft_min={}, p_min={})",
            spec_cfg.draft_max, spec_cfg.draft_min, spec_cfg.draft_p_min
        );
    }
    let mut st = EngineState::new(&ctx)?;
    loop {
        let Some(work) = pop_tick_work(ctx.sched, &st.slots)? else {
            // Shutdown: fail active slots with 503 so HTTP handlers report service-unavailable
            // instead of observing a dropped reply channel (500), matching `coordinator.rs`.
            fail_active_slots(ctx.sched, &mut st, 503, "server is shutting down");
            let was_paged = st.paged.is_some();
            drop(st);
            if was_paged {
                crate::alloc::clear_cache();
            }
            return Ok(());
        };
        super::slot_ops::run_slot_ops(&ctx, &mut st, work.slot_ops);
        admit_jobs(&ctx, &mut st, work.admit);
        run_embed_jobs(ctx.model, work.embed);
        run_rerank_jobs(ctx.model, ctx.tok, ctx.sched.paged_kv(), st.rerank_cache.as_mut(), work.rerank);
        if !st.slots.is_empty() {
            crate::serve::ctx_shift::shift_full_slots(
                ctx.model, ctx.sched.ctx_size, ctx.sched.persist(), Some(ctx.sched), &mut st.slots,
            );
            step_slots(&ctx, &mut st);
            super::aux_lane::release_idle(&ctx, &mut st);
        }
        if let Some(disk) = st.disk.as_mut() {
            disk.drain_spills(ctx.model, ctx.kv_cfg, st.radix.take_spills());
        }
    }
}

impl<'a> EngineCtx<'a> {
    /// Startup: resolve the chunk policy (logging it), stop ids, default DRY breakers and reuse/spec gates.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::serve) fn new(
        model: &'a LlamaModel, tok: &'a Tokenizer, sched: &'a Arc<SharedScheduler>, kv_cfg: KvCacheConfig,
        prefill_chunk: usize, profile: ServeProfile,
        coop_prefill_chunk: Option<usize>, mtp_draft_k: usize, mtp_draft_p_min: f32, mtp_min_accept: f32,
    ) -> Result<Self> {
        let prefill_chunk = prefill_chunk.max(1);
        let (chunk_policy, profile_policy) = CoopChunkPolicy::for_model(
            model, sched.num_slots, sched.ctx_size, kv_cfg, prefill_chunk, profile, coop_prefill_chunk,
        );
        eprintln!(
            "rustymetal serve policy: profile={}, coop_prefill_floor={}, coop_prefill_ceil={}{}",
            profile.as_str(), chunk_policy.arch_floor, chunk_policy.mem_ceiling,
            coop_prefill_chunk.map_or(String::new(), |n| format!(", override={n}")),
        );
        let mut kv_cfg = kv_cfg;
        kv_cfg.prefill_chunk = if sched.paged_kv() && model.nemotron_h.as_ref().is_some_and(|nh| nh.is_mamba_stack()) {
            Some(prefill_chunk.max(kv_cfg.prefill_chunk.unwrap_or(0)))
        } else {
            kv_cfg.prefill_chunk.or(Some(prefill_chunk))
        };
        let stop_ids = default_stop_token_ids(tok);
        let default_breakers = dry_breakers_from_tokenizer(tok, &default_dry_breakers())?;
        let allow_prefix_reuse = kv_cfg.window.is_none()
            && !matches!(model.config.rope_scaling, crate::rope::Scaling::Dynamic { .. });
        let allow_spec_lookup = allow_prefix_reuse && model.arch_caps().spec.supports_spec_verify;
        let is_recurrent_model = profile_policy.is_recurrent_model;
        let (rw_slots, rw_mib) = sched.rewind_options();
        let rewind_ring = RewindRingConfig::for_model(rw_slots, rw_mib, allow_prefix_reuse, model, &kv_cfg);
        Ok(EngineCtx {
            model,
            tok,
            sched,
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
            mtp_draft_p_min,
            mtp_min_accept,
            pruned_draft_head: None,
            spec: SpecCtx {
                draft: None,
                sidecar: None,
                min_accept: mtp_min_accept,
                cfg: SpecConfig::default(),
                counters: sched.spec_counters_ref(),
                target_vocab: model.config.vocab_size,
                media_placeholder: None,
            },
        })
    }
}

impl EngineState {
    /// Startup: allocate every slot's KV cache (+ Qwen4 MTP state), the rerank cache and the vocab trie.
    pub(in crate::serve) fn new(ctx: &EngineCtx<'_>) -> Result<Self> {
        if ctx.sched.embeddings_only() {
            return Ok(EngineState {
                radix: RadixPrefixCache::new(0),
                paged: None,
                clock: 0,
                slots: Vec::new(),
                rerank_cache: None,
                vocab_trie: None,
                disk: None,
            });
        }
        let (model, kv_cfg) = (ctx.model, ctx.kv_cfg);
        if ctx.sched.paged_kv() {
            if let Some(dfa_cap) = ctx.profile_policy.grammar_dfa_lru_cap {
                crate::grammar::set_grammar_cache_cap(dfa_cap);
            }
            if ctx.profile_policy.prewarm_json_object_grammar {
                let _ = crate::grammar::cached_compile_json_object_grammar();
            }
            let paged = crate::serve::paged::PagedEngineState::new(
                model,
                kv_cfg,
                ctx.sched.num_slots,
                ctx.sched.ctx_size,
                ctx.sched.paged_kv_test_blocks(),
                ctx.profile_policy.radix_cap,
                &ctx.sched.persist().kv_spill,
                None,
            )?;
            let ring_off = RewindRingConfig { cap: 0, ..ctx.rewind_ring };
            let slots: Vec<EngineSlot> = (0..ctx.sched.num_slots)
                .map(|id| EngineSlot {
                    id,
                    cache: crate::serve::paged::SlotKv::Paged(paged.pool.new_seq()),
                    mtp_state: None,
                    mtp_last_hc: None,
                    draft: None,
                    cached_tokens: Vec::new(),
                    system_anchor: None,
                    shared_anchor: None,
                    body_anchor: None,
                    prompt_anchor: None,
                    last_used: 0,
                    active: None,
                    shifted_keep: None,
                    lora: Default::default(),
                    ns: Default::default(),
                    cache_gen: 0,
                    rewind_ring: SlotRewindRing::new(id, ring_off),
                })
                .collect();
            for s in &slots {
                ctx.sched.update_slot_rewind(s.id, s.rewind_ring.status());
            }
            let vocab_trie = VocabByteTrie::build(ctx.tok, &ctx.stop_ids, model.config.vocab_size).ok();
            return Ok(EngineState {
                radix: RadixPrefixCache::new(0),
                paged: Some(paged),
                clock: 0,
                slots,
                rerank_cache: None,
                vocab_trie,
                disk: None,
            });
        }
        let mtp_head = (ctx.allow_spec_lookup && ctx.mtp_draft_k > 0 && model.adapter.is_none())
            .then(|| model.mtp_head())
            .flatten();
        let use_mtp = mtp_head.is_some();
        let mut radix = RadixPrefixCache::new_with_limits(
            ctx.sched.num_slots,
            ctx.profile_policy.radix_cap,
            ctx.profile_policy.radix_max_bytes,
        );
        if let Some(dfa_cap) = ctx.profile_policy.grammar_dfa_lru_cap {
            crate::grammar::set_grammar_cache_cap(dfa_cap);
        }
        if ctx.profile_policy.prewarm_json_object_grammar {
            let _ = crate::grammar::cached_compile_json_object_grammar();
        }
        let pc = ctx.sched.persist();
        let disk = match &pc.cache_disk {
            Some(dir) if ctx.allow_prefix_reuse => {
                let fp = crate::serve::slot_store::model_fingerprint(model, &kv_cfg, &pc.model_id)?;
                radix.enable_spill();
                Some(crate::serve::disk_cache::DiskPromptCache::open(dir, pc.cache_disk_max_size, pc.cache_disk_min_tokens.max(1), fp)?)
            }
            Some(_) => {
                eprintln!("--cache-disk ignored: prefix reuse is disabled for this model / KV mode");
                None
            }
            None => None,
        };
        let slots: Vec<EngineSlot> = (0..ctx.sched.num_slots)
            .map(|id| {
                let mut cache = model.new_cache_with(kv_cfg)?;
                cache.set_radix_owner_id(ctx.sched.radix_owner_id());
                cache.set_mtp_capture(use_mtp || ctx.spec.sidecar.is_some());
                Ok(EngineSlot {
                    id,
                    cache: cache.into(),
                    mtp_state: mtp_head.map(|h| h.new_state(kv_cfg.for_draft())).transpose()?,
                    mtp_last_hc: None,
                    draft: ctx.spec.draft.map(|dm| SlotDraftState::new(dm, kv_cfg.for_draft())).transpose()?,
                    cached_tokens: Vec::new(),
                    system_anchor: None,
                    shared_anchor: None,
                    body_anchor: None,
                    prompt_anchor: None,
                    last_used: 0,
                    active: None,
                    shifted_keep: None,
                    lora: Default::default(),
                    ns: Default::default(),
                    cache_gen: 0,
                    rewind_ring: SlotRewindRing::new(id, ctx.rewind_ring),
                })
            })
            .collect::<Result<_>>()?;
        for s in &slots {
            ctx.sched.update_slot_rewind(s.id, s.rewind_ring.status());
        }
        let mut rerank_cache = model.new_cache_with(kv_cfg)?;
        rerank_cache.set_radix_owner_id(ctx.sched.radix_owner_id());
        let rerank_cache = Some(rerank_cache);
        let vocab_trie = VocabByteTrie::build(ctx.tok, &ctx.stop_ids, model.config.vocab_size).ok();
        Ok(EngineState { radix, paged: None, clock: 0, slots, rerank_cache, vocab_trie, disk })
    }
}

/// Phase 1: wait for work (or active slots), then pop this tick's jobs under one brief mutex hold.
///
/// Admission/prep runs off-mutex afterwards so HTTP `enqueue()` and `GET /slots` never stall behind
/// vocab scans or radix lookups. Returns `None` on shutdown.
fn pop_tick_work(sched: &SharedScheduler, slots: &[EngineSlot]) -> Result<Option<TickWork>> {
    let idle_slots = slots.iter().take(sched.num_slots).filter(|s| s.active.is_none()).count();
    let has_active_slots = idle_slots < slots.len();
    let mut g = sched.inner.lock().map_err(|_| Error::Internal("scheduler mutex poisoned".into()))?;
    while !g.shutdown
        && g.pending.is_empty()
        && (g.pending_bg.is_empty() || g.bg_retry.is_some_and(|at| at > std::time::Instant::now()))
        && g.pending_embed.is_empty()
        && g.pending_rerank.is_empty()
        && g.pending_slot_ops.is_empty()
        && !has_active_slots
    {
        g = if let Some(at) = g.bg_retry.filter(|_| !g.pending_bg.is_empty()) {
            sched.cv.wait_timeout(g, at.saturating_duration_since(std::time::Instant::now())).map(|(g, _)| g).map_err(|_| ())
        } else {
            sched.cv.wait(g).map_err(|_| ())
        }.map_err(|_| Error::Internal("scheduler condvar poisoned".into()))?;
    }
    if g.shutdown {
        return Ok(None);
    }
    let admit = super::aux_lane::pop_generation(&mut g, idle_slots, slots.len() == sched.num_slots, sched.paged_kv());
    // Interleave at most 1 embed + 1 rerank job per tick when generation slots are active
    // so bursty embed/rerank traffic never freezes active SSE decode streams.
    let any_gen = has_active_slots || !admit.is_empty();
    let embed: Vec<EmbedJob> = if any_gen {
        g.pending_embed.pop_front().into_iter().collect()
    } else {
        g.pending_embed.drain(..).collect()
    };
    let rerank: Vec<RerankJob> = if any_gen {
        g.pending_rerank.pop_front().into_iter().collect()
    } else {
        g.pending_rerank.drain(..).collect()
    };
    let slot_ops = g.pending_slot_ops.drain(..).collect();
    Ok(Some(TickWork { admit, embed, rerank, slot_ops }))
}

/// Phase 3: embed each popped embedding job and reply with the vectors or the first error.
fn run_embed_jobs(model: &LlamaModel, embed_jobs: Vec<EmbedJob>) {
    for mut ej in embed_jobs {
        let mut out_vecs = Vec::with_capacity(ej.inputs.len());
        let mut err_out: Option<(u16, String)> = None;
        for item in &mut ej.inputs {
            match crate::serve::embed::run_causal_embed_item(model, item, ej.opts) {
                Ok(v) => out_vecs.push(v),
                Err(Error::InvalidArgument(m)) | Err(Error::Unsupported(m)) => {
                    err_out = Some((400, m));
                    break;
                }
                Err(e) => {
                    err_out = Some((500, e.to_string()));
                    break;
                }
            }
        }
        let _ = ej.tx.send(match err_out {
            Some(err) => Err(err),
            None => Ok(out_vecs),
        });
    }
}

/// Phase 4: score each popped rerank job on the dedicated rerank cache and reply.
fn run_rerank_jobs(model: &LlamaModel, tok: &Tokenizer, paged_kv: bool, rerank_cache: Option<&mut KvCache>, rerank_jobs: Vec<RerankJob>) {
    let Some(rerank_cache) = rerank_cache else {
        let msg = if paged_kv {
            crate::serve::paged::ERR_PAGED_RERANK
        } else {
            "server started with --embeddings (use POST /v1/embeddings)"
        };
        for rj in rerank_jobs {
            let _ = rj.tx.send(Err((400, msg.into())));
        }
        return;
    };
    for rj in rerank_jobs {
        let res = crate::embed::rerank_documents(
            model,
            tok,
            rerank_cache,
            &rj.query,
            &rj.documents,
            rj.instruction.as_deref(),
            rj.top_n,
        );
        let mapped = res.map_err(|e| match e {
            Error::InvalidArgument(m) | Error::Unsupported(m) => (400, m),
            other => (500, other.to_string()),
        });
        let _ = rj.tx.send(mapped);
    }
}

/// Phase 5: cooperative batched decode + shortest-remaining-prefill-first fallback stepping.
///
/// Pick at most ONE prefilling slot per tick (fewest remaining prompt tokens, then earliest
/// `started_at`, then lowest `slot.id`) so concurrent cold bursts finish sequentially
/// (`1x, 2x, 3x, 4x`) instead of stalling every slot to `Nx` TTFT.
fn step_slots(ctx: &EngineCtx<'_>, st: &mut EngineState) {
    let step_prefill_chunk = ctx.chunk_policy.chunk_for_slots(&st.slots, ctx.sched.pending_len());
    let (fallback_slots, prefill_stepped) = if st.paged.is_some() {
        crate::serve::paged::batch::step_ready_decode_batch_paged(ctx, st, true)
    } else {
        crate::serve::batch_step::step_ready_decode_batch(
            ctx,
            st.vocab_trie.as_ref(),
            ctx.sched.pending_len(),
            true,
            &mut st.radix,
            &mut st.clock,
            &mut st.slots,
        )
    };
    let chosen_prefill = if prefill_stepped {
        None
    } else {
        super::aux_lane::pick_prefill(fallback_slots.iter().map(|&idx| (idx, &st.slots[idx])))
    };
    for slot_idx in fallback_slots {
        let is_prefilling = st.slots[slot_idx]
            .active
            .as_ref()
            .is_some_and(|a| a.prefill_pos < a.job.prompt_tokens.len());
        if is_prefilling && chosen_prefill != Some(slot_idx) {
            continue;
        }
        let _ = if st.paged.is_some() {
            crate::serve::paged::step::step_fallback_slot_paged(ctx, st, slot_idx, step_prefill_chunk)
        } else {
            step_fallback_slot(ctx, st, slot_idx, step_prefill_chunk)
        };
    }
}

/// Phase 5b: step one fallback slot (prefill chunk or decode token), then retire, keep or reset it.
/// Returns the number of prompt tokens forward-evaluated (`0` on decode, cancel, or error).
fn step_fallback_slot(ctx: &EngineCtx<'_>, st: &mut EngineState, slot_idx: usize, step_prefill_chunk: usize) -> usize {
    let Some(mut act) = st.slots[slot_idx].active.take() else {
        return 0;
    };
    if act.job.cancelled.load(Ordering::Relaxed) {
        abort_cancelled_slot(ctx, &mut st.radix, &mut st.clock, &mut st.slots[slot_idx], &act);
        return 0;
    }
    st.clock += 1;
    ctx.sched.metrics.inc_decode();
    let _lora = st.slots[slot_idx].lora.override_guard();
    let (prev_pos, prev_reused) = (act.prefill_pos, act.reused_tokens);
    let step_res = step_slot(
        ctx.model,
        ctx.tok,
        &ctx.stop_ids,
        st.vocab_trie.as_ref(),
        step_prefill_chunk,
        ctx.allow_prefix_reuse,
        ctx.allow_spec_lookup,
        ctx.mtp_draft_k,
        ctx.mtp_draft_p_min,
        ctx.mtp_min_accept,
        ctx.pruned_draft_head,
        &ctx.spec,
        &mut st.radix,
        ctx.rewind_ring,
        ctx.sched,
        st.clock,
        &mut st.slots,
        slot_idx,
        &mut act,
    );
    let evaluated = act
        .prefill_pos
        .saturating_sub(prev_pos)
        .saturating_sub(act.reused_tokens.saturating_sub(prev_reused));
    match step_res {
        Ok(true) => {
            crate::serve::batch_prefill::complete_slot(ctx, &mut st.radix, &mut st.clock, &mut st.slots, slot_idx, &mut act);
            if act.job.cache.loop_depth.is_some() && let Ok(cache) = ctx.model.new_cache_with(ctx.kv_cfg) {
                let slot = &mut st.slots[slot_idx];
                super::slot_ops::reset_slot(slot, cache, Some(ctx.sched));
                ctx.sched.update_slot(slot.id, false, None, 0, act.completion_tokens);
            }
            evaluated
        }
        Ok(false) => {
            let slot = &mut st.slots[slot_idx];
            ctx.sched.update_slot(
                slot.id,
                true,
                Some(act.job.req_id),
                slot.cached_tokens.len(),
                act.completion_tokens,
            );
            slot.active = Some(act);
            evaluated
        }
        Err(e) => {
            reset_slot_after_error(ctx, &mut st.slots[slot_idx], &act, &e);
            0
        }
    }
}

/// Phase 5b (cancelled): unified SSE cancel cleanup (drain cache, never push aborted turn).
fn abort_cancelled_slot(
    ctx: &EngineCtx<'_>, radix: &mut RadixPrefixCache, clock: &mut u64, slot: &mut EngineSlot, act: &ActiveJob,
) {
    cancel_active_slot(
        ctx.model, ctx.kv_cfg, ctx.allow_prefix_reuse, radix, ctx.sched, clock, slot, act,
    );
}

/// Phase 5b (error): report the error to the client and reset the slot to a fresh, anchor-free cache.
fn reset_slot_after_error(ctx: &EngineCtx<'_>, slot: &mut EngineSlot, act: &ActiveJob, e: &Error) {
    eprintln!("[slot {}] req #{}: error: {e}", slot.id, act.job.req_id);
    let _ = act.job.tx.send(JobEvent::Error { code: 500, message: e.to_string() });
    if let Ok(mut fresh) = ctx.model.new_cache_with(ctx.kv_cfg) {
        fresh.set_radix_owner_id(ctx.sched.radix_owner_id());
        fresh.qwen4_capture_res_hc = slot.mtp_state.is_some();
        slot.cache = fresh.into();
        slot.lora = ctx.sched.lora.static_slot_lora();
        slot.ns = crate::serve::radix::PrefixNamespace::static_model(slot.lora.key.clone());
    }
    if let Some(ms) = slot.mtp_state.as_mut() {
        ms.clear();
    }
    slot.mtp_last_hc = None;
    slot.cached_tokens.clear();
    slot.system_anchor = None;
    slot.shared_anchor = None;
    slot.body_anchor = None;
    slot.prompt_anchor = None;
    slot.invalidate_rewind_ring(Some(ctx.sched));
    ctx.sched.update_slot(slot.id, false, None, 0, 0);
}

// ---------------------------------------------------------------------------
// Multi-model coordinator building blocks (Option A shared GPU loop)
// ---------------------------------------------------------------------------

impl EngineState {
    pub(in crate::serve) fn has_active_slots(&self) -> bool {
        self.slots.iter().any(|s| s.active.is_some())
    }

    pub(in crate::serve) fn has_decode_ready(&self) -> bool {
        self.slots.iter().any(|s| {
            s.active
                .as_ref()
                .is_some_and(|a| a.prefill_pos >= a.job.prompt_tokens.len())
        })
    }

    pub(in crate::serve) fn has_prefill_pending(&self) -> bool {
        self.slots.iter().any(|s| {
            s.active
                .as_ref()
                .is_some_and(|a| a.prefill_pos < a.job.prompt_tokens.len())
        })
    }
}

/// Generation jobs and slot ops popped by the multi-model coordinator's phase 0.
pub(in crate::serve) struct AdmitWork {
    pub(in crate::serve) admit: Vec<(GenerationJob, std::time::Instant)>,
    pub(in crate::serve) slot_ops: Vec<crate::serve::slot_store::SlotOp>,
}

/// Non-blocking pop for the multi-model coordinator (`allow_admit = false` while `Draining`).
///
/// Embed/rerank jobs are left queued: [`pop_aux_jobs`] takes them in the cycle that runs them, so
/// the queue limit and the reported queue depth keep counting them until then.
pub(in crate::serve) fn pop_work_nonblocking(
    sched: &SharedScheduler,
    slots: &[EngineSlot],
    allow_admit: bool,
) -> Result<AdmitWork> {
    let idle_slots = if allow_admit {
        slots.iter().take(sched.num_slots).filter(|s| s.active.is_none()).count()
    } else {
        0
    };
    let mut g = sched.inner.lock().map_err(|_| Error::Internal("scheduler mutex poisoned".into()))?;
    let admit = super::aux_lane::pop_generation(&mut g, idle_slots, allow_admit && slots.len() == sched.num_slots, sched.paged_kv());
    let slot_ops = g.pending_slot_ops.drain(..).collect();
    Ok(AdmitWork { admit, slot_ops })
}

/// Whether `sched` has a queued embed or rerank job.
pub(in crate::serve) fn has_queued_aux(sched: &SharedScheduler) -> bool {
    sched
        .inner
        .lock()
        .is_ok_and(|g| !g.pending_embed.is_empty() || !g.pending_rerank.is_empty())
}

/// Pop at most one embed and one rerank job to run now (the single-model loop's per-tick
/// interleave while generation is active).
pub(in crate::serve) fn pop_aux_jobs(sched: &SharedScheduler) -> (Vec<EmbedJob>, Vec<RerankJob>) {
    let Ok(mut g) = sched.inner.lock() else {
        return (Vec::new(), Vec::new());
    };
    let embed = g.pending_embed.pop_front().into_iter().collect();
    let rerank = g.pending_rerank.pop_front().into_iter().collect();
    (embed, rerank)
}

/// Run slot persistence ops and admission for one model (the caller context-shifts every cycle).
pub(in crate::serve) fn run_admit_phase(
    ctx: &EngineCtx<'_>,
    st: &mut EngineState,
    slot_ops: Vec<crate::serve::slot_store::SlotOp>,
    admit: Vec<(GenerationJob, std::time::Instant)>,
) {
    if !slot_ops.is_empty() {
        super::slot_ops::run_slot_ops(ctx, st, slot_ops);
    }
    if !admit.is_empty() {
        admit_jobs(ctx, st, admit);
    }
}

/// Phase 1 (decode-first pass): step all decode-ready slots for one model.
///
/// When `allow_piggyback` is `false` (another model also has decode work), no prefill slot is
/// piggybacked onto the decode batch so sibling decode latency is protected. Returns `true` if
/// a prefill was piggybacked.
pub(in crate::serve) fn step_decode_pass(
    ctx: &EngineCtx<'_>,
    st: &mut EngineState,
    allow_piggyback: bool,
) -> bool {
    let step_prefill_chunk = ctx.chunk_policy.chunk_for_slots(&st.slots, ctx.sched.pending_len());
    let (fallback_slots, prefill_stepped) = if st.paged.is_some() {
        crate::serve::paged::batch::step_ready_decode_batch_paged(ctx, st, allow_piggyback)
    } else {
        crate::serve::batch_step::step_ready_decode_batch(
            ctx,
            st.vocab_trie.as_ref(),
            ctx.sched.pending_len(),
            allow_piggyback,
            &mut st.radix,
            &mut st.clock,
            &mut st.slots,
        )
    };
    // Step only decode-ready fallback slots here; prefilling slots wait for Phase 2.
    for slot_idx in fallback_slots {
        let is_decode = st.slots[slot_idx]
            .active
            .as_ref()
            .is_some_and(|a| a.prefill_pos >= a.job.prompt_tokens.len());
        if is_decode {
            let _ = if st.paged.is_some() {
                crate::serve::paged::step::step_fallback_slot_paged(ctx, st, slot_idx, step_prefill_chunk)
            } else {
                step_fallback_slot(ctx, st, slot_idx, step_prefill_chunk)
            };
        }
    }
    super::aux_lane::release_idle(ctx, st);
    prefill_stepped
}

/// Phase 2 (prefill pass): step at most ONE prefilling slot by this model's `prefill_chunk`,
/// capped at `max_chunk` tokens when given. Returns how many prompt tokens were forward-evaluated.
pub(in crate::serve) fn step_one_prefill(ctx: &EngineCtx<'_>, st: &mut EngineState, max_chunk: Option<usize>) -> usize {
    let chosen = super::aux_lane::pick_prefill(st.slots.iter().enumerate());
    let Some(slot_idx) = chosen else {
        return 0;
    };
    let step_prefill_chunk = ctx.chunk_policy.chunk_for_slots(&st.slots, ctx.sched.pending_len());
    let chunk = max_chunk.map_or(step_prefill_chunk, |cap| step_prefill_chunk.min(cap));
    let tokens = if st.paged.is_some() {
        crate::serve::paged::step::step_fallback_slot_paged(ctx, st, slot_idx, chunk)
    } else {
        step_fallback_slot(ctx, st, slot_idx, chunk)
    };
    super::aux_lane::release_idle(ctx, st);
    tokens
}

/// Phase 2 (aux): run the popped embedding / rerank jobs for this model.
pub(in crate::serve) fn run_aux_jobs(
    ctx: &EngineCtx<'_>,
    st: &mut EngineState,
    embed: Vec<EmbedJob>,
    rerank: Vec<RerankJob>,
) {
    if !embed.is_empty() {
        run_embed_jobs(ctx.model, embed);
    }
    if !rerank.is_empty() {
        run_rerank_jobs(ctx.model, ctx.tok, ctx.sched.paged_kv(), st.rerank_cache.as_mut(), rerank);
    }
}

/// Flush pending `--cache-disk` radix spills for this model.
pub(in crate::serve) fn drain_disk_spills(ctx: &EngineCtx<'_>, st: &mut EngineState) {
    if let Some(disk) = st.disk.as_mut() {
        disk.drain_spills(ctx.model, ctx.kv_cfg, st.radix.take_spills());
    }
}

/// Fail every active slot on this model with `code`/`msg` (used on panic/fatal error isolation).
pub(in crate::serve) fn fail_active_slots(sched: &SharedScheduler, st: &mut EngineState, code: u16, msg: &str) {
    for slot in &mut st.slots {
        if let Some(act) = slot.active.take() {
            let _ = act.job.tx.send(JobEvent::Error { code, message: msg.into() });
        }
        if slot.cache.is_paged() {
            crate::serve::paged::reset_paged_slot(slot, Some(sched), st.paged.as_mut().and_then(|p| p.spill.as_mut()));
        } else {
            sched.update_slot(slot.id, false, None, 0, 0);
        }
    }
}
