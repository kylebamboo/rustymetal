//! Bounded, non-speculative background jobs that borrow only an idle slot's execution position.

use super::tick::{EngineCtx, EngineState};
use super::{GenerationJob, JobEvent, QueueInner};
use crate::json::Json;
use crate::serve::http::HttpRequest;
use crate::serve::radix::{EngineSlot, RewindRingConfig, SlotRewindRing};
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

const AGING: Duration = Duration::from_secs(18);
const CACHE_TOKENS: usize = 4096;
type Queued = (GenerationJob, Instant);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum RequestLane {
    #[default]
    Foreground,
    Aux,
}

pub(super) fn classify(req: &HttpRequest, root: &Json) -> RequestLane {
    let explicit = req
        .headers
        .get("x-rustymetal-lane")
        .is_some_and(|v| v == "aux");
    if explicit || matches_aux_preamble(root) {
        RequestLane::Aux
    } else {
        RequestLane::Foreground
    }
}

fn matches_aux_preamble(root: &Json) -> bool {
    root.get("stream").and_then(Json::as_bool) != Some(true)
        && root.get("tools").is_none_or(Json::is_null)
        && root
            .get("max_tokens")
            .and_then(Json::as_u64)
            .is_some_and(|max| max <= 256)
        && root
            .get("messages")
            .and_then(Json::as_array)
            .is_some_and(|messages| {
                messages.len() <= 2
                    && messages.iter().any(|message| {
                        matches!(
                            message.get("role").and_then(Json::as_str),
                            Some("user" | "system")
                        ) && message
                            .get("content")
                            .and_then(Json::as_str)
                            .is_some_and(|content| {
                                let content = content.trim_start();
                                content.starts_with("### Task:")
                                    && content.contains("<chat_history>")
                            })
                    })
            })
}

impl QueueInner {
    pub(super) fn background_ready(&mut self, now: Instant) -> bool {
        if self.pending_bg.is_empty() || self.bg_retry.is_some_and(|at| now >= at) {
            self.bg_retry = None;
        }
        !self.pending_bg.is_empty() && self.bg_retry.is_none()
    }
}

pub(super) fn pop_generation(
    g: &mut QueueInner,
    mut idle_slots: usize,
    mut scratch_idle: bool,
    paged_kv: bool,
) -> Vec<Queued> {
    if paged_kv {
        scratch_idle = false;
    }
    let mut admit = Vec::with_capacity(idle_slots + usize::from(scratch_idle));
    while idle_slots > 0 || scratch_idle {
        let now = Instant::now();
        let bg_allowed = if paged_kv { idle_slots > 0 } else { scratch_idle };
        let bg_ready = g.background_ready(now) && bg_allowed;
        let aged = bg_ready
            && g.pending_bg
                .front()
                .is_some_and(|(_, at)| now.duration_since(*at) >= AGING);
        let next = if aged {
            g.pending_bg.pop_front()
        } else {
            (idle_slots > 0)
                .then(|| g.pending.pop_front())
                .flatten()
                .or_else(|| bg_ready.then(|| g.pending_bg.pop_front()).flatten())
        };
        let Some((job, enq)) = next else { break };
        if job.cancelled.load(Ordering::Acquire) {
            continue;
        }
        if job.is_aux() && !paged_kv {
            scratch_idle = false;
        } else {
            idle_slots -= 1;
        }
        admit.push((job, enq));
    }
    admit
}

pub(super) fn pick_prefill<'a>(
    slots: impl Iterator<Item = (usize, &'a EngineSlot)>,
) -> Option<usize> {
    slots
        .filter_map(|(idx, slot)| {
            let act = slot.active.as_ref()?;
            let remaining = act.job.prompt_tokens.len().saturating_sub(act.prefill_pos);
            let defer = act.job.is_aux() && act.enqueued_at.elapsed() < AGING;
            (remaining > 0).then_some((defer, remaining, act.started_at, slot.id, idx))
        })
        .min()
        .map(|(_, _, _, _, idx)| idx)
}

pub(super) fn requeue(g: &mut QueueInner, queued: Queued) {
    if queued.0.is_aux() {
        g.pending_bg.push_front(queued)
    } else {
        g.pending.push_front(queued)
    }
}

fn singleton(ctx: &EngineCtx<'_>) -> bool {
    ctx.model.arch_caps().depth.native_batch_decode == crate::nn::NativeBatchKind::SingleSlotOnly
}

pub(super) fn serial_scratch_active(ctx: &EngineCtx<'_>, st: &EngineState) -> bool {
    st.slots.len() > ctx.sched.num_slots && singleton(ctx)
}

pub(super) fn reserve_slot(
    ctx: &EngineCtx<'_>,
    st: &mut EngineState,
    mut job: GenerationJob,
    enqueued: Instant,
) -> Option<(GenerationJob, usize)> {
    let limit = ctx.sched.ctx_size.min(CACHE_TOKENS);
    let prompt = job.prompt_tokens.len();
    if prompt >= limit {
        let _ = job.tx.send(JobEvent::Error {
            code: 400,
            message: format!("auxiliary prompt must be shorter than {limit} tokens"),
        });
        return None;
    }
    job.max_new = job.max_new.min(limit - prompt);
    let target = prompt + job.max_new;
    let estimate = ctx.model.kv_estimate(
        prompt.min(ctx.chunk_policy.mem_ceiling),
        target,
        &ctx.kv_cfg,
        crate::kvcache::KvUse::MultiTurn,
    );
    // A single-slot architecture may use model-owned staging. Only run it once every
    // foreground forward is idle, on the same execution position and a distinct cache.
    if st.slots.len() > ctx.sched.num_slots
        || (singleton(ctx) && st.has_active_slots())
        || crate::kvcache::check_memory(
            usize::try_from(crate::alloc::live_bytes())
                .unwrap_or(0)
                .max(ctx.model.weight_bytes()),
            &estimate,
        )
        .is_err()
    {
        if enqueued.elapsed() >= AGING {
            let _ = job.tx.send(JobEvent::Error {
                code: 503,
                message: "auxiliary cache unavailable".into(),
            });
        } else if let Ok(mut g) = ctx.sched.inner.lock() {
            g.bg_retry = Some((Instant::now() + Duration::from_millis(50)).min(enqueued + AGING));
            g.pending_bg.push_front((job, enqueued));
        }
        return None;
    }
    let mut cache = match ctx.model.new_cache_with(ctx.kv_cfg) {
        Ok(cache) => cache,
        Err(err) => {
            let _ = job.tx.send(JobEvent::Error {
                code: 500,
                message: err.to_string(),
            });
            return None;
        }
    };
    ctx.model.reserve_kv(&mut cache, target);
    let id = st.slots.len();
    let scratch = EngineSlot {
        id,
        cache: cache.into(),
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
        rewind_ring: SlotRewindRing::new(
            id,
            RewindRingConfig {
                cap: 0,
                ..ctx.rewind_ring
            },
        ),
    };
    st.slots.push(scratch);
    Some((job, id))
}

pub(super) fn release_idle(ctx: &EngineCtx<'_>, st: &mut EngineState) {
    if st.slots.len() > ctx.sched.num_slots
        && st.slots.last().is_some_and(|slot| slot.active.is_none())
    {
        st.slots.pop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aux_requires_the_entire_preamble_conjunction() {
        for (body, aux) in [
            (
                r####"{"messages":[{"role":"user","content":"### Task: Title\n<chat_history>"}],"max_tokens":256}"####,
                true,
            ),
            (
                r####"{"messages":[{"role":"user","content":"### Task: Title\n<chat_history>"}],"max_tokens":257}"####,
                false,
            ),
            (
                r####"{"messages":[{"role":"user","content":"### Task: Title\n<chat_history>"}],"max_tokens":64,"stream":true}"####,
                false,
            ),
            (
                r####"{"messages":[{"role":"user","content":"### Task: Title\n<chat_history>"}],"max_tokens":64,"tools":[]}"####,
                false,
            ),
            (
                r####"{"messages":[{"role":"user","content":"Name five cities."}],"max_tokens":64}"####,
                false,
            ),
            (
                r####"{"messages":[{"role":"user","content":"### Task: Follow up"}],"max_tokens":64}"####,
                false,
            ),
        ] {
            let root = crate::json::parse(body).unwrap();
            assert_eq!(matches_aux_preamble(&root), aux);
        }
    }

    #[test]
    fn router_auxiliary_retry_is_idle_until_its_deadline() {
        let tok = crate::tokenizer::Tokenizer::from_json(&crate::json::parse(
            r#"{"model":{"type":"BPE","vocab":{"a":0},"merges":[]},"pre_tokenizer":{"type":"ByteLevel"},"decoder":{"type":"ByteLevel"}}"#,
        ).unwrap()).unwrap();
        let render = crate::serve::chat::ChatRenderConfig::build(&tok, false, false, None, None).unwrap();
        let sched = crate::serve::engine::SharedScheduler::new(
            "test".into(), 64, 1, 8, false, None, false, crate::ExecMode::Exact, std::sync::Arc::new(render),
        );
        let now = Instant::now();
        let retry = now + Duration::from_secs(1);
        let mut job = crate::serve::radix::reuse::tests::dummy_job(vec![1]);
        job.cache.lane = RequestLane::Aux;
        {
            let mut g = sched.inner.lock().unwrap();
            g.pending_bg.push_back((job, now));
            g.bg_retry = Some(retry);
        }
        assert!(!sched.has_queued_work());
        assert_eq!(sched.background_retry(), Some(retry));
        let mut g = sched.inner.lock().unwrap();
        assert!(g.background_ready(retry));
        assert!(g.bg_retry.is_none());
        g.pending_bg.clear();
        g.bg_retry = Some(retry);
        assert!(!g.background_ready(now));
        assert!(g.bg_retry.is_none());
    }

    #[test]
    fn auxiliary_queue_promotes_aged_jobs_without_allowing_speculation() {
        use crate::serve::radix::reuse::tests::dummy_job;
        use std::collections::VecDeque;
        let now = Instant::now();
        let mut bg = dummy_job(vec![4, 5]);
        bg.cache.lane = RequestLane::Aux;
        assert!(!bg.allow_spec());
        let foreground = dummy_job(vec![1, 2]);
        assert!(foreground.allow_spec());
        let mut queues = QueueInner {
            pending: VecDeque::from([(foreground, now)]),
            pending_bg: VecDeque::from([(bg, now)]),
            pending_embed: VecDeque::new(),
            pending_rerank: VecDeque::new(),
            pending_slot_ops: VecDeque::new(),
            bg_retry: None,
            shutdown: false,
        };
        let ready = pop_generation(&mut queues, 1, true, false);
        assert_eq!(ready.len(), 2);
        assert!(!ready[0].0.is_aux());
        assert!(ready[1].0.is_aux());
        let [(foreground, _), (bg, _)] = <[_; 2]>::try_from(ready).ok().unwrap();
        queues.pending.push_back((foreground, now));
        queues.pending_bg.push_back((bg, now - AGING));
        let ready = pop_generation(&mut queues, 1, true, false);
        assert!(ready[0].0.is_aux());
        assert!(!ready[1].0.is_aux());
    }
}
