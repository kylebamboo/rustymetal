//! Queue wait and drain for standalone scheduler ticks.

use super::{EmbedJob, EngineSlot, Error, GenerationJob, Instant, Ordering, RerankJob, Result, SharedScheduler, TickWork};

/// Phase 1: wait for work (or active slots), then pop this tick's jobs under one brief mutex hold.
///
/// Admission/prep runs off-mutex afterwards so HTTP `enqueue()` and `GET /slots` never stall behind
/// vocab scans or radix lookups. Returns `None` on shutdown.
pub(super) fn pop_tick_work(sched: &SharedScheduler, slots: &[EngineSlot]) -> Result<Option<TickWork>> {
    let idle_slots = slots.iter().take(sched.num_slots).filter(|s| s.active.is_none()).count();
    let has_active_slots = idle_slots < slots.len();
    let vision_wake = sched.vision()
        .and_then(|vision| vision.store.vision_idle_poll_interval())
        .map(|interval| Instant::now() + interval);
    let mut g = sched.inner.lock().map_err(|_| Error::Internal("scheduler mutex poisoned".into()))?;
    while !g.shutdown
        && g.pending.is_empty()
        && (g.pending_bg.is_empty() || g.bg_retry.is_some_and(|at| at > std::time::Instant::now()))
        && g.pending_embed.is_empty()
        && g.pending_rerank.is_empty()
        && g.pending_slot_ops.is_empty()
        && !has_active_slots
    {
        let now = Instant::now();
        if vision_wake.is_some_and(|at| now >= at) {
            break;
        }
        let bg_wake = g.bg_retry.filter(|_| !g.pending_bg.is_empty());
        let wake = vision_wake.into_iter().chain(bg_wake).min();
        g = if let Some(at) = wake {
            sched.cv.wait_timeout(g, at.saturating_duration_since(now)).map(|(g, _)| g).map_err(|_| ())
        } else {
            sched.cv.wait(g).map_err(|_| ())
        }.map_err(|_| Error::Internal("scheduler condvar poisoned".into()))?;
    }
    if g.shutdown {
        return Ok(None);
    }
    if vision_wake.is_some() {
        // Drop canceled image jobs even when all slots are occupied. Their queue leases
        // would otherwise keep an idle projector resident until a slot opens.
        let keep = |(job, _): &(GenerationJob, Instant)| job.media.is_empty() || !job.cancelled.load(Ordering::Acquire);
        g.pending.retain(keep);
        g.pending_bg.retain(keep);
    }
    let admit = super::super::aux_lane::pop_generation(&mut g, idle_slots, slots.len() == sched.num_slots, sched.paged_kv());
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
