//! Prometheus-compatible `GET /metrics` (`--metrics`), mirroring llama.cpp's `llamacpp:*` server
//! metrics under the `rustymetal:` prefix (both prefixes are emitted for drop-in dashboards).

use super::engine::PrefixBreakReason;
use super::engine::SharedScheduler;
use super::media::vision_snapshot;
use super::radix::ActiveJob;
use crate::vision::media::VisionResidencySnapshot;
use std::fmt::Write as _;
use std::io::Write as _;
use std::net::TcpStream;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// Monotonic server counters updated by the engine thread on request completion.
#[derive(Debug, Default)]
pub struct ServeMetrics {
    enabled: AtomicBool,
    prefix_breaks: [AtomicU64; 5],
    loop_guard_triggers: [AtomicU64; 4],
    prompt_tokens: AtomicU64,
    prompt_us: AtomicU64,
    predicted_tokens: AtomicU64,
    predicted_us: AtomicU64,
    n_decode: AtomicU64,
    requests_completed: AtomicU64,
    mtp_drafted: AtomicU64,
    mtp_accepted: AtomicU64,
    mtp_draft_steps: AtomicU64,
    ttft_us_sum: AtomicU64,
    ttft_count: AtomicU64,
    ttft_last_us: AtomicU64,
    requests_rejected_429: AtomicU64,
    model_failures: AtomicU64,
    rewind_ring_hits: AtomicU64,
    rewind_ring_misses: AtomicU64,
    rewind_ring_evictions: AtomicU64,
    rewind_ring_bytes: AtomicU64,
    replay_bytes: Arc<AtomicU64>,
    piggyback_steps: AtomicU64,
    piggyback_prefill_tokens: AtomicU64,
    piggyback_tile_capped: AtomicU64,
    decode_stalls_gt30ms: AtomicU64,
    decode_stalls_gt50ms: AtomicU64,
    kv_spill_events: AtomicU64,
    kv_spill_page_ins: AtomicU64,
    kv_spill_page_outs: AtomicU64,
    kv_spill_transcoded_v2b: AtomicU64,
    kv_spill_escalated_exact: AtomicU64,
    kv_spill_bytes: AtomicU64,
}

/// Point-in-time telemetry snapshot for one model (used by `GET /v1/models` and `GET /metrics`).
#[derive(Clone, Debug, Default)]
pub struct ModelMetricsSnapshot {
    pub queue_depth: usize,
    pub active_slots: usize,
    pub total_slots: usize,
    pub kv_tokens: usize,
    pub kv_cap: usize,
    pub prompt_tokens: u64,
    pub prompt_seconds: f64,
    pub predicted_tokens: u64,
    pub predicted_seconds: f64,
    pub prompt_tok_s: f64,
    pub decode_tok_s: f64,
    pub n_decode: u64,
    pub requests_completed: u64,
    pub requests_rejected_429: u64,
    pub model_failures: u64,
    pub ttft_count: u64,
    pub ttft_seconds_sum: f64,
    pub ttft_avg_ms: f64,
    pub ttft_last_ms: f64,
    pub drafted: u64,
    pub accepted: u64,
    pub mtp_drafted: u64,
    pub mtp_accepted: u64,
    pub mtp_draft_steps: u64,
    pub mtp_avg_accept_len: f64,
    pub rewind_ring_hits: u64,
    pub rewind_ring_misses: u64,
    pub rewind_ring_evictions: u64,
    pub rewind_ring_bytes: u64,
    pub piggyback_steps: u64,
    pub piggyback_prefill_tokens: u64,
    pub piggyback_tile_capped: u64,
    pub decode_stalls_gt30ms: u64,
    pub decode_stalls_gt50ms: u64,
    pub radix_trunk_mma_dispatches: u64,
    pub radix_trunk_queries_batched: u64,
    pub radix_trunk_kv_bytes_saved: u64,
    pub radix_trunk_resident_bytes: u64,
    pub kv_spill_events: u64,
    pub kv_spill_page_ins: u64,
    pub kv_spill_page_outs: u64,
    pub kv_spill_transcoded_v2b: u64,
    pub kv_spill_escalated_exact: u64,
    pub kv_spill_bytes: u64,
}

/// A reservation in the same host budget as the persistent rewind rings.
pub(super) struct ReplayHostBytes {
    bytes: u64,
    reserved: Arc<AtomicU64>,
}

impl Drop for ReplayHostBytes {
    fn drop(&mut self) {
        self.reserved.fetch_sub(self.bytes, Ordering::Relaxed);
    }
}

impl ServeMetrics {
    pub(super) fn record_loop_guard(&self, reason: &super::loop_guard::LoopGuardTrigger) {
        self.loop_guard_triggers[reason.index() - 1].fetch_add(1, Ordering::Relaxed);
    }

    pub(super) fn record_prefix_break(&self, reason: PrefixBreakReason) {
        self.prefix_breaks[reason as usize].fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn record_kv_spill_event(&self) {
        self.kv_spill_events.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn record_kv_spill_pages(&self, page_ins: u64, page_outs: u64, transcoded_v2b: u64, live_bytes: u64) {
        self.kv_spill_page_ins.fetch_add(page_ins, Ordering::Relaxed);
        self.kv_spill_page_outs.fetch_add(page_outs, Ordering::Relaxed);
        self.kv_spill_transcoded_v2b.fetch_add(transcoded_v2b, Ordering::Relaxed);
        self.kv_spill_bytes.store(live_bytes, Ordering::Relaxed);
    }

    pub(crate) fn record_kv_spill_escalated_exact(&self) {
        self.kv_spill_escalated_exact.fetch_add(1, Ordering::Relaxed);
        self.kv_spill_events.fetch_add(1, Ordering::Relaxed);
    }

    pub fn set_enabled(&self, on: bool) {
        self.enabled.store(on, Ordering::Relaxed);
    }

    pub fn enabled(&self) -> bool {
        self.enabled.load(Ordering::Relaxed)
    }

    /// Count one model decode/verify forward pass (`llamacpp:n_decode_total`).
    pub(super) fn inc_decode(&self) {
        self.n_decode.fetch_add(1, Ordering::Relaxed);
    }

    /// Record a 429 queue-full rejection for this model.
    pub(super) fn inc_rejected_429(&self) {
        self.requests_rejected_429.fetch_add(1, Ordering::Relaxed);
    }

    /// Record a model-level failure (panic or fatal GPU error) isolated by the coordinator.
    pub(super) fn inc_model_failure(&self) {
        self.model_failures.fetch_add(1, Ordering::Relaxed);
    }

    /// Record a turn-rewind ring hit.
    pub(super) fn inc_rewind_hit(&self) {
        self.rewind_ring_hits.fetch_add(1, Ordering::Relaxed);
    }

    /// Record a turn-rewind ring miss or rejected restore fallback.
    pub(super) fn inc_rewind_miss(&self) {
        self.rewind_ring_misses.fetch_add(1, Ordering::Relaxed);
    }

    /// Record `n` turn-rewind ring evictions.
    pub(super) fn add_rewind_evictions(&self, n: u64) {
        self.rewind_ring_evictions.fetch_add(n, Ordering::Relaxed);
    }

    pub(super) fn reserve_replay(&self, bytes: usize, limit: usize) -> Option<ReplayHostBytes> {
        let bytes = bytes as u64;
        let available = (limit as u64).saturating_sub(self.rewind_ring_bytes.load(Ordering::Relaxed));
        let mut reserved = self.replay_bytes.load(Ordering::Relaxed);
        loop {
            let total = reserved.checked_add(bytes).filter(|&total| total <= available)?;
            match self.replay_bytes.compare_exchange_weak(reserved, total, Ordering::Relaxed, Ordering::Relaxed) {
                Ok(_) => return Some(ReplayHostBytes { bytes, reserved: Arc::clone(&self.replay_bytes) }),
                Err(next) => reserved = next,
            }
        }
    }

    pub(super) fn replay_bytes(&self) -> u64 {
        self.replay_bytes.load(Ordering::Relaxed)
    }

    fn rewind_bytes(&self) -> u64 {
        self.rewind_ring_bytes.load(Ordering::Relaxed).saturating_add(self.replay_bytes())
    }

    /// Set the current live pageable host bytes held by this model's rewind rings.
    pub(super) fn set_rewind_bytes(&self, bytes: u64) {
        self.rewind_ring_bytes.store(bytes, Ordering::Relaxed);
    }

    /// Saturatingly subtract `freed` bytes from the live rewind ring byte gauge.
    pub(super) fn sub_rewind_bytes(&self, freed: u64) {
        if freed == 0 {
            return;
        }
        let mut cur = self.rewind_ring_bytes.load(Ordering::Relaxed);
        while let Err(next) = self.rewind_ring_bytes.compare_exchange_weak(
            cur,
            cur.saturating_sub(freed),
            Ordering::Relaxed,
            Ordering::Relaxed,
        ) {
            cur = next;
        }
    }

    /// Record a piggybacked prefill step (`tokens` prompt tokens; `tile_capped` if tile-slack truncated it).
    pub(super) fn record_piggyback(&self, tokens: u64, tile_capped: bool) {
        self.piggyback_steps.fetch_add(1, Ordering::Relaxed);
        self.piggyback_prefill_tokens.fetch_add(tokens, Ordering::Relaxed);
        if tile_capped {
            self.piggyback_tile_capped.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Record inter-token latency for a verified token after the first token (`> 30 ms` / `> 50 ms`).
    pub(super) fn record_decode_itl(&self, itl: std::time::Duration) {
        if itl > std::time::Duration::from_millis(30) {
            self.decode_stalls_gt30ms.fetch_add(1, Ordering::Relaxed);
            if itl > std::time::Duration::from_millis(50) {
                self.decode_stalls_gt50ms.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    /// Fold one request's MTP counters (`proposed`, `accepted`, `draft_steps`) into the server totals.
    pub(super) fn record_mtp_stats(&self, stats: &crate::mtp::MtpRequestStats) {
        self.mtp_drafted.fetch_add(stats.proposed as u64, Ordering::Relaxed);
        self.mtp_accepted.fetch_add(stats.accepted as u64, Ordering::Relaxed);
        self.mtp_draft_steps.fetch_add(stats.draft_steps as u64, Ordering::Relaxed);
    }

    /// Fold a finished request's prompt/generation token counts, timings, TTFT and MTP stats.
    pub(super) fn record_completion(&self, act: &ActiveJob) {
        let prompt = act.job.prompt_tokens.len().saturating_sub(act.reused_tokens) as u64;
        let (prompt_us, gen_us) = match act.prefill_done_at {
            Some(t) => (t.duration_since(act.started_at).as_micros(), t.elapsed().as_micros()),
            None => (act.started_at.elapsed().as_micros(), 0),
        };
        let clamp = |v: u128| u64::try_from(v).unwrap_or(u64::MAX);
        self.prompt_tokens.fetch_add(prompt, Ordering::Relaxed);
        self.prompt_us.fetch_add(clamp(prompt_us), Ordering::Relaxed);
        self.predicted_tokens.fetch_add(act.completion_tokens as u64, Ordering::Relaxed);
        self.predicted_us.fetch_add(clamp(gen_us), Ordering::Relaxed);
        self.requests_completed.fetch_add(1, Ordering::Relaxed);
        self.record_mtp_stats(&act.mtp_stats);
        if let Some(t_first) = act.first_token_at.or(act.prefill_done_at) {
            let ttft_us = clamp(t_first.saturating_duration_since(act.enqueued_at).as_micros());
            self.ttft_us_sum.fetch_add(ttft_us, Ordering::Relaxed);
            self.ttft_count.fetch_add(1, Ordering::Relaxed);
            self.ttft_last_us.store(ttft_us, Ordering::Relaxed);
        }
    }

    pub(crate) fn snapshot(&self, sched: &SharedScheduler) -> ModelMetricsSnapshot {
        let ld = |a: &AtomicU64| a.load(Ordering::Relaxed);
        let secs = |a: &AtomicU64| ld(a) as f64 / 1e6;
        let snaps = sched.slot_snapshots();
        let active_slots = snaps.iter().filter(|s| s.is_processing).count();
        let kv_tokens: usize = snaps.iter().map(|s| s.n_past).sum();
        let kv_cap: usize = snaps.iter().map(|s| s.n_ctx).sum::<usize>().max(1);
        let rate = |tok: u64, s: f64| if s > 0.0 { tok as f64 / s } else { 0.0 };
        let (pt, ps) = (ld(&self.prompt_tokens), secs(&self.prompt_us));
        let (gt, gs) = (ld(&self.predicted_tokens), secs(&self.predicted_us));
        let spec = sched.spec_counters();
        let mtp_drafted = ld(&self.mtp_drafted);
        let mtp_accepted = ld(&self.mtp_accepted);
        let mtp_draft_steps = ld(&self.mtp_draft_steps);
        let mtp_avg_accept_len = if mtp_draft_steps > 0 {
            1.0 + mtp_accepted as f64 / mtp_draft_steps as f64
        } else {
            0.0
        };
        let drafted = mtp_drafted + spec.draft_model.drafted + spec.ngram.drafted;
        let accepted = mtp_accepted + spec.draft_model.accepted + spec.ngram.accepted;
        let ttft_count = ld(&self.ttft_count);
        let ttft_us_sum = ld(&self.ttft_us_sum);
        let ttft_last_us = ld(&self.ttft_last_us);
        let owner_id = sched.radix_owner_id();
        let rt = crate::eval::fast_radix_trunk::radix_trunk_stats_for_owner(owner_id);
        let rt_res = crate::kvcache::radix_trunk_resident_bytes_for_owner(owner_id);
        ModelMetricsSnapshot {
            queue_depth: sched.total_queue_depth(),
            active_slots,
            total_slots: snaps.len(),
            kv_tokens,
            kv_cap,
            prompt_tokens: pt,
            prompt_seconds: ps,
            predicted_tokens: gt,
            predicted_seconds: gs,
            prompt_tok_s: rate(pt, ps),
            decode_tok_s: rate(gt, gs),
            n_decode: ld(&self.n_decode),
            requests_completed: ld(&self.requests_completed),
            requests_rejected_429: ld(&self.requests_rejected_429),
            model_failures: ld(&self.model_failures),
            ttft_count,
            ttft_seconds_sum: ttft_us_sum as f64 / 1e6,
            ttft_avg_ms: if ttft_count > 0 { (ttft_us_sum as f64 / ttft_count as f64) / 1e3 } else { 0.0 },
            ttft_last_ms: ttft_last_us as f64 / 1e3,
            drafted,
            accepted,
            mtp_drafted,
            mtp_accepted,
            mtp_draft_steps,
            mtp_avg_accept_len,
            rewind_ring_hits: ld(&self.rewind_ring_hits),
            rewind_ring_misses: ld(&self.rewind_ring_misses),
            rewind_ring_evictions: ld(&self.rewind_ring_evictions),
            rewind_ring_bytes: self.rewind_bytes(),
            piggyback_steps: ld(&self.piggyback_steps),
            piggyback_prefill_tokens: ld(&self.piggyback_prefill_tokens),
            piggyback_tile_capped: ld(&self.piggyback_tile_capped),
            decode_stalls_gt30ms: ld(&self.decode_stalls_gt30ms),
            decode_stalls_gt50ms: ld(&self.decode_stalls_gt50ms),
            radix_trunk_mma_dispatches: rt.mma_dispatches,
            radix_trunk_queries_batched: rt.queries_batched,
            radix_trunk_kv_bytes_saved: rt.kv_bytes_saved,
            radix_trunk_resident_bytes: rt_res,
            kv_spill_events: ld(&self.kv_spill_events),
            kv_spill_page_ins: ld(&self.kv_spill_page_ins),
            kv_spill_page_outs: ld(&self.kv_spill_page_outs),
            kv_spill_transcoded_v2b: ld(&self.kv_spill_transcoded_v2b),
            kv_spill_escalated_exact: ld(&self.kv_spill_escalated_exact),
            kv_spill_bytes: ld(&self.kv_spill_bytes),
        }
    }
}

fn write_prefix_metrics<'a>(out: &mut String, models: impl Iterator<Item = &'a SharedScheduler> + Clone) {
    let _ = writeln!(out, "# TYPE rustymetal_prefix_breaks_total counter");
    for reason in PrefixBreakReason::ALL {
        let count = models.clone().map(|sched| sched.metrics.prefix_breaks[reason as usize].load(Ordering::Relaxed)).sum::<u64>();
        let _ = writeln!(out, "rustymetal_prefix_breaks_total{{reason=\"{}\"}} {count}", reason.label());
    }
}

fn write_loop_guard_metrics<'a>(out: &mut String, models: impl Iterator<Item = &'a SharedScheduler> + Clone) {
    let _ = writeln!(out, "# TYPE rustymetal_loop_guard_triggers_total counter");
    for (index, reason) in super::loop_guard::TRIGGER_TAGS[1..].iter().enumerate() {
        let count = models.clone().map(|sched| sched.metrics.loop_guard_triggers[index].load(Ordering::Relaxed)).sum::<u64>();
        let _ = writeln!(out, "rustymetal_loop_guard_triggers_total{{reason=\"{reason}\"}} {count}");
    }
}

fn render(sched: &SharedScheduler) -> String {
    let m = &sched.metrics;
    let ld = |a: &AtomicU64| a.load(Ordering::Relaxed);
    let secs = |a: &AtomicU64| ld(a) as f64 / 1e6;
    let snaps = sched.slot_snapshots();
    let busy = snaps.iter().filter(|s| s.is_processing).count();
    let kv_tokens: usize = snaps.iter().map(|s| s.n_past).sum();
    let kv_cap: usize = snaps.iter().map(|s| s.n_ctx).sum::<usize>().max(1);
    let rate = |tok: u64, s: f64| if s > 0.0 { tok as f64 / s } else { 0.0 };
    let (pt, ps) = (ld(&m.prompt_tokens), secs(&m.prompt_us));
    let (gt, gs) = (ld(&m.predicted_tokens), secs(&m.predicted_us));
    // All speculation sources: MTP (Qwen4, DeepSeek2, GLM), draft model, and n-gram prompt lookup.
    let spec = sched.spec_counters();
    let mtp_drafted = ld(&m.mtp_drafted);
    let mtp_accepted = ld(&m.mtp_accepted);
    let mtp_draft_steps = ld(&m.mtp_draft_steps);
    let mtp_avg_accept_len = if mtp_draft_steps > 0 {
        1.0 + mtp_accepted as f64 / mtp_draft_steps as f64
    } else {
        0.0
    };
    let drafted = mtp_drafted + spec.draft_model.drafted + spec.ngram.drafted;
    let accepted = mtp_accepted + spec.draft_model.accepted + spec.ngram.accepted;
    let rows: [(&str, &str, &str, String); 14] = [
        ("prompt_tokens_total", "counter", "Number of prompt tokens processed.", pt.to_string()),
        ("prompt_seconds_total", "counter", "Prompt process time.", format!("{ps}")),
        ("tokens_predicted_total", "counter", "Number of generation tokens processed.", gt.to_string()),
        ("tokens_predicted_seconds_total", "counter", "Predict process time.", format!("{gs}")),
        ("n_decode_total", "counter", "Total number of model forward (decode) passes.", ld(&m.n_decode).to_string()),
        ("requests_completed_total", "counter", "Number of completed generation requests.", ld(&m.requests_completed).to_string()),
        ("prompt_tokens_seconds", "gauge", "Average prompt throughput in tokens/s.", format!("{}", rate(pt, ps))),
        ("predicted_tokens_seconds", "gauge", "Average generation throughput in tokens/s.", format!("{}", rate(gt, gs))),
        ("kv_cache_usage_ratio", "gauge", "KV-cache usage. 1 means 100 percent usage.", format!("{}", kv_tokens as f64 / kv_cap as f64)),
        ("kv_cache_tokens", "gauge", "KV-cache tokens.", kv_tokens.to_string()),
        ("requests_processing", "gauge", "Number of requests processing.", busy.to_string()),
        ("requests_deferred", "gauge", "Number of requests deferred (queued).", sched.pending_len().to_string()),
        ("n_draft_total", "counter", "Speculative draft tokens proposed (MTP, draft model, n-gram).", drafted.to_string()),
        ("n_draft_accepted_total", "counter", "Speculative draft tokens accepted (MTP, draft model, n-gram).", accepted.to_string()),
    ];
    let mut out = String::new();
    for prefix in "rustymetal llamacpp".split_whitespace() {
        for (name, kind, help, val) in &rows {
            let _ = writeln!(out, "# HELP {prefix}:{name} {help}\n# TYPE {prefix}:{name} {kind}\n{prefix}:{name} {val}");
        }
    }
    let rt = crate::eval::fast_radix_trunk::radix_trunk_stats();
    let rt_res = crate::kvcache::radix_trunk_resident_bytes();
    let _ = writeln!(
        out,
        "# HELP rustymetal:mtp_avg_accept_len Average tokens emitted per MTP verify step (1 + accepted / draft_steps; 0 when no MTP steps).\n\
         # TYPE rustymetal:mtp_avg_accept_len gauge\n\
         rustymetal:mtp_avg_accept_len {mtp_avg_accept_len}\n\
         # HELP rustymetal:rewind_ring_hits_total Turn-boundary rewind ring hits.\n\
         # TYPE rustymetal:rewind_ring_hits_total counter\n\
         rustymetal:rewind_ring_hits_total {}\n\
         # HELP rustymetal:rewind_ring_misses_total Turn-boundary rewind ring misses and rejected restore fallbacks.\n\
         # TYPE rustymetal:rewind_ring_misses_total counter\n\
         rustymetal:rewind_ring_misses_total {}\n\
         # HELP rustymetal:rewind_ring_evictions_total Turn-boundary rewind ring evictions.\n\
         # TYPE rustymetal:rewind_ring_evictions_total counter\n\
         rustymetal:rewind_ring_evictions_total {}\n\
         # HELP rustymetal:rewind_ring_bytes Live pageable host bytes held by turn-boundary rewind rings.\n\
         # TYPE rustymetal:rewind_ring_bytes gauge\n\
         rustymetal:rewind_ring_bytes {}\n\
         # HELP rustymetal:piggyback_steps_total Number of batched decode steps carrying a piggybacked prefill chunk.\n\
         # TYPE rustymetal:piggyback_steps_total counter\n\
         rustymetal:piggyback_steps_total {}\n\
         # HELP rustymetal:piggyback_prefill_tokens_total Total prompt tokens evaluated via piggybacked prefill chunks.\n\
         # TYPE rustymetal:piggyback_prefill_tokens_total counter\n\
         rustymetal:piggyback_prefill_tokens_total {}\n\
         # HELP rustymetal:piggyback_tile_capped_total Piggybacked prefill chunks shortened by tile-slack capping.\n\
         # TYPE rustymetal:piggyback_tile_capped_total counter\n\
         rustymetal:piggyback_tile_capped_total {}\n\
         # HELP rustymetal:decode_stalls_gt30ms_total Verified post-TTFT decode token intervals exceeding 30 ms.\n\
         # TYPE rustymetal:decode_stalls_gt30ms_total counter\n\
         rustymetal:decode_stalls_gt30ms_total {}\n\
         # HELP rustymetal:decode_stalls_gt50ms_total Verified post-TTFT decode token intervals exceeding 50 ms.\n\
         # TYPE rustymetal:decode_stalls_gt50ms_total counter\n\
         rustymetal:decode_stalls_gt50ms_total {}\n\
         # HELP rustymetal:radix_trunk_mma_dispatches_total Number of Radix-Trunk Split-K MMA dispatches.\n\
         # TYPE rustymetal:radix_trunk_mma_dispatches_total counter\n\
         rustymetal:radix_trunk_mma_dispatches_total {}\n\
         # HELP rustymetal:radix_trunk_queries_batched_total Total GQA query rows batched through Radix-Trunk MMA.\n\
         # TYPE rustymetal:radix_trunk_queries_batched_total counter\n\
         rustymetal:radix_trunk_queries_batched_total {}\n\
         # HELP rustymetal:radix_trunk_kv_bytes_saved_total Estimated avoided shared-trunk KV read bytes ((B - 1) * trunk_bytes).\n\
         # TYPE rustymetal:radix_trunk_kv_bytes_saved_total counter\n\
         rustymetal:radix_trunk_kv_bytes_saved_total {}\n\
         # HELP rustymetal:radix_trunk_resident_bytes Deduplicated resident bytes held by live shared KV trunks.\n\
         # TYPE rustymetal:radix_trunk_resident_bytes gauge\n\
         rustymetal:radix_trunk_resident_bytes {}\n\
         # HELP rustymetal:kv_spill_events_total Requests or steps emitting X-RustyMetal-Kv-Spill.\n\
         # TYPE rustymetal:kv_spill_events_total counter\n\
         rustymetal:kv_spill_events_total {}\n\
         # HELP rustymetal:kv_spill_page_ins_total Cold sealed KV pages faulted in from host/NVMe spill arena.\n\
         # TYPE rustymetal:kv_spill_page_ins_total counter\n\
         rustymetal:kv_spill_page_ins_total {}\n\
         # HELP rustymetal:kv_spill_page_outs_total Sealed KV pages evicted from GPU to host/NVMe spill arena.\n\
         # TYPE rustymetal:kv_spill_page_outs_total counter\n\
         rustymetal:kv_spill_page_outs_total {}\n\
         # HELP rustymetal:kv_spill_transcoded_v2b_total Evicted SealedTq4 pages transcoded V4->V2 on spill.\n\
         # TYPE rustymetal:kv_spill_transcoded_v2b_total counter\n\
         rustymetal:kv_spill_transcoded_v2b_total {}\n\
         # HELP rustymetal:kv_spill_escalated_exact_total Turn-boundary lossless ResponseStore exact recalls.\n\
         # TYPE rustymetal:kv_spill_escalated_exact_total counter\n\
         rustymetal:kv_spill_escalated_exact_total {}\n\
         # HELP rustymetal:kv_spill_bytes Live bytes held in host/NVMe KV spill arena.\n\
         # TYPE rustymetal:kv_spill_bytes gauge\n\
         rustymetal:kv_spill_bytes {}",
        ld(&m.rewind_ring_hits),
        ld(&m.rewind_ring_misses),
        ld(&m.rewind_ring_evictions),
        m.rewind_bytes(),
        ld(&m.piggyback_steps),
        ld(&m.piggyback_prefill_tokens),
        ld(&m.piggyback_tile_capped),
        ld(&m.decode_stalls_gt30ms),
        ld(&m.decode_stalls_gt50ms),
        rt.mma_dispatches,
        rt.queries_batched,
        rt.kv_bytes_saved,
        rt_res,
        ld(&m.kv_spill_events),
        ld(&m.kv_spill_page_ins),
        ld(&m.kv_spill_page_outs),
        ld(&m.kv_spill_transcoded_v2b),
        ld(&m.kv_spill_escalated_exact),
        ld(&m.kv_spill_bytes),
    );
    write_vision_metrics(&mut out, vision_snapshot(sched.vision()));
    out
}

const VISION_METRICS: [(&str, &str, &str); 4] = [
    ("vision_loaded", "gauge", "Whether the vision projector is resident."),
    ("vision_resident_bytes", "gauge", "Logical bytes of resident vision projector weights."),
    ("vision_loads_total", "counter", "Successful vision projector loads."),
    ("vision_evictions_total", "counter", "Idle vision projector evictions."),
];

fn vision_metric_values(vision: VisionResidencySnapshot) -> [u64; 4] {
    [
        u64::from(vision.is_vision_loaded),
        vision.vision_resident_bytes,
        vision.vision_loads,
        vision.vision_evictions,
    ]
}

pub(super) fn write_vision_metrics(out: &mut String, vision: VisionResidencySnapshot) {
    for ((name, kind, help), val) in VISION_METRICS.into_iter().zip(vision_metric_values(vision)) {
        let _ = writeln!(out, "# HELP rustymetal:{name} {help}\n# TYPE rustymetal:{name} {kind}\nrustymetal:{name} {val}");
    }
}

/// `GET /metrics`: Prometheus text exposition, or `501` unless the server runs with `--metrics`.
#[allow(dead_code)]
pub(super) fn handle_metrics(stream: &mut TcpStream, sched: &SharedScheduler) {
    if !sched.metrics.enabled() {
        let _ = super::http::write_error(stream, 501, "not_supported_error", "metrics are disabled (start the server with --metrics)");
        return;
    }
    let mut body = render(sched);
    write_prefix_metrics(&mut body, std::iter::once(sched));
    write_loop_guard_metrics(&mut body, std::iter::once(sched));
    write_prometheus(stream, &body);
}

fn prom_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            _ => out.push(c),
        }
    }
    out
}

fn render_router_metrics(
    memory_used_bytes: u64,
    memory_budget_bytes: u64,
    models: &[(String, Option<&SharedScheduler>, &'static str, bool, u64)],
) -> String {
    let mut out = String::new();
    // Single-model drop-in compatibility: emit the unlabeled rustymetal:/llamacpp: series first.
    if models.len() == 1
        && let Some(sched) = models[0].1
    {
        out.push_str(&render(sched));
    }
    let _ = writeln!(
        out,
        "# HELP rustymetal:router_memory_used_bytes Resident + loading model memory reserved by the router.\n\
         # TYPE rustymetal:router_memory_used_bytes gauge\n\
         rustymetal:router_memory_used_bytes {memory_used_bytes}\n\
         # HELP rustymetal:router_memory_budget_bytes Total unified memory budget configured for the router.\n\
         # TYPE rustymetal:router_memory_budget_bytes gauge\n\
         rustymetal:router_memory_budget_bytes {memory_budget_bytes}"
    );
    write_prefix_metrics(&mut out, models.iter().filter_map(|model| model.1));
    write_loop_guard_metrics(&mut out, models.iter().filter_map(|model| model.1));
    let vision: Vec<_> = models.iter().map(|(alias, sched, ..)| {
        let snapshot = vision_snapshot(sched.and_then(SharedScheduler::vision));
        (prom_escape(alias), vision_metric_values(snapshot))
    }).collect();
    for (i, (name, kind, help)) in VISION_METRICS.into_iter().enumerate() {
        let _ = writeln!(out, "# HELP rustymetal:model_{name} {help}\n# TYPE rustymetal:model_{name} {kind}");
        for (label, values) in &vision {
            let _ = writeln!(out, "rustymetal:model_{name}{{model=\"{label}\"}} {}", values[i]);
        }
    }
    let defs: [(&str, &str, &str); 33] = [
        ("model_queue_depth", "gauge", "Pending requests queued for this model."),
        ("model_active_slots", "gauge", "Active processing slots for this model."),
        ("model_ttft_seconds_sum", "counter", "Cumulative time to first token in seconds."),
        ("model_ttft_seconds_count", "counter", "Number of requests with recorded TTFT."),
        ("model_ttft_last_ms", "gauge", "Most recent request time to first token in milliseconds."),
        ("model_prompt_tokens_seconds", "gauge", "Average prompt throughput in tokens/s."),
        ("model_predicted_tokens_seconds", "gauge", "Average decode throughput in tokens/s."),
        ("model_prompt_tokens_total", "counter", "Total prompt tokens processed."),
        ("model_tokens_predicted_total", "counter", "Total completion tokens generated."),
        ("model_memory_bytes", "gauge", "Estimated resident memory footprint (weights + KV) in bytes."),
        ("model_healthy", "gauge", "Model health (1 = ready/healthy, 0 = otherwise)."),
        ("model_requests_rejected_429_total", "counter", "Requests rejected with HTTP 429 due to full model queue."),
        ("model_failures_total", "counter", "Isolated model-level panics or fatal GPU errors."),
        ("model_mtp_avg_accept_len", "gauge", "Average tokens emitted per MTP verify step (1 + accepted / draft_steps; 0 when no MTP steps)."),
        ("model_rewind_ring_hits_total", "counter", "Turn-boundary rewind ring hits."),
        ("model_rewind_ring_misses_total", "counter", "Turn-boundary rewind ring misses and rejected restore fallbacks."),
        ("model_rewind_ring_evictions_total", "counter", "Turn-boundary rewind ring evictions."),
        ("model_rewind_ring_bytes", "gauge", "Live pageable host bytes held by turn-boundary rewind rings."),
        ("model_piggyback_steps_total", "counter", "Number of batched decode steps carrying a piggybacked prefill chunk."),
        ("model_piggyback_prefill_tokens_total", "counter", "Total prompt tokens evaluated via piggybacked prefill chunks."),
        ("model_piggyback_tile_capped_total", "counter", "Piggybacked prefill chunks shortened by tile-slack capping."),
        ("model_decode_stalls_gt30ms_total", "counter", "Verified post-TTFT decode token intervals exceeding 30 ms."),
        ("model_decode_stalls_gt50ms_total", "counter", "Verified post-TTFT decode token intervals exceeding 50 ms."),
        ("model_radix_trunk_mma_dispatches_total", "counter", "Number of Radix-Trunk Split-K MMA dispatches."),
        ("model_radix_trunk_queries_batched_total", "counter", "Total GQA query rows batched through Radix-Trunk MMA."),
        ("model_radix_trunk_kv_bytes_saved_total", "counter", "Estimated avoided shared-trunk KV read bytes ((B - 1) * trunk_bytes)."),
        ("model_radix_trunk_resident_bytes", "gauge", "Deduplicated resident bytes held by live shared KV trunks."),
        ("model_kv_spill_events_total", "counter", "Requests or steps emitting X-RustyMetal-Kv-Spill."),
        ("model_kv_spill_page_ins_total", "counter", "Cold sealed KV pages faulted in from host/NVMe spill arena."),
        ("model_kv_spill_page_outs_total", "counter", "Sealed KV pages evicted from GPU to host/NVMe spill arena."),
        ("model_kv_spill_transcoded_v2b_total", "counter", "Evicted SealedTq4 pages transcoded V4->V2 on spill."),
        ("model_kv_spill_escalated_exact_total", "counter", "Turn-boundary lossless ResponseStore exact recalls."),
        ("model_kv_spill_bytes", "gauge", "Live bytes held in host/NVMe KV spill arena."),
    ];
    let snaps: Vec<(String, ModelMetricsSnapshot, &'static str, bool, u64)> = models
        .iter()
        .map(|(alias, sched, state, healthy, mem)| {
            let snap = sched.map_or_else(ModelMetricsSnapshot::default, |s| s.metrics.snapshot(s));
            (prom_escape(alias), snap, *state, *healthy, *mem)
        })
        .collect();
    for (name, kind, help) in defs {
        let _ = writeln!(out, "# HELP rustymetal:{name} {help}\n# TYPE rustymetal:{name} {kind}");
        for (lbl, s, state, healthy, mem) in &snaps {
            let val = match name {
                "model_queue_depth" => s.queue_depth.to_string(),
                "model_active_slots" => s.active_slots.to_string(),
                "model_ttft_seconds_sum" => format!("{}", s.ttft_seconds_sum),
                "model_ttft_seconds_count" => s.ttft_count.to_string(),
                "model_ttft_last_ms" => format!("{}", s.ttft_last_ms),
                "model_prompt_tokens_seconds" => format!("{}", s.prompt_tok_s),
                "model_predicted_tokens_seconds" => format!("{}", s.decode_tok_s),
                "model_prompt_tokens_total" => s.prompt_tokens.to_string(),
                "model_tokens_predicted_total" => s.predicted_tokens.to_string(),
                "model_memory_bytes" => mem.to_string(),
                "model_healthy" => u8::from(*healthy).to_string(),
                "model_requests_rejected_429_total" => s.requests_rejected_429.to_string(),
                "model_failures_total" => s.model_failures.to_string(),
                "model_mtp_avg_accept_len" => format!("{}", s.mtp_avg_accept_len),
                "model_rewind_ring_hits_total" => s.rewind_ring_hits.to_string(),
                "model_rewind_ring_misses_total" => s.rewind_ring_misses.to_string(),
                "model_rewind_ring_evictions_total" => s.rewind_ring_evictions.to_string(),
                "model_rewind_ring_bytes" => s.rewind_ring_bytes.to_string(),
                "model_piggyback_steps_total" => s.piggyback_steps.to_string(),
                "model_piggyback_prefill_tokens_total" => s.piggyback_prefill_tokens.to_string(),
                "model_piggyback_tile_capped_total" => s.piggyback_tile_capped.to_string(),
                "model_decode_stalls_gt30ms_total" => s.decode_stalls_gt30ms.to_string(),
                "model_decode_stalls_gt50ms_total" => s.decode_stalls_gt50ms.to_string(),
                "model_radix_trunk_mma_dispatches_total" => s.radix_trunk_mma_dispatches.to_string(),
                "model_radix_trunk_queries_batched_total" => s.radix_trunk_queries_batched.to_string(),
                "model_radix_trunk_kv_bytes_saved_total" => s.radix_trunk_kv_bytes_saved.to_string(),
                "model_radix_trunk_resident_bytes" => s.radix_trunk_resident_bytes.to_string(),
                "model_kv_spill_events_total" => s.kv_spill_events.to_string(),
                "model_kv_spill_page_ins_total" => s.kv_spill_page_ins.to_string(),
                "model_kv_spill_page_outs_total" => s.kv_spill_page_outs.to_string(),
                "model_kv_spill_transcoded_v2b_total" => s.kv_spill_transcoded_v2b.to_string(),
                "model_kv_spill_escalated_exact_total" => s.kv_spill_escalated_exact.to_string(),
                "model_kv_spill_bytes" => s.kv_spill_bytes.to_string(),
                _ => "0".into(),
            };
            if name == "model_healthy" {
                let _ = writeln!(out, "rustymetal:{name}{{model=\"{lbl}\",state=\"{state}\"}} {val}");
            } else {
                let _ = writeln!(out, "rustymetal:{name}{{model=\"{lbl}\"}} {val}");
            }
        }
    }
    out
}

/// Render per-model labeled Prometheus metrics (and single-model unlabeled compatibility series
/// when `models.len() == 1` and loaded).
pub(super) fn handle_router_metrics(
    stream: &mut TcpStream,
    enabled: bool,
    memory_used_bytes: u64,
    memory_budget_bytes: u64,
    models: &[(String, Option<&SharedScheduler>, &'static str, bool, u64)],
) {
    if !enabled {
        let _ = super::http::write_error(stream, 501, "not_supported_error", "metrics are disabled (start the server with --metrics)");
        return;
    }
    let out = render_router_metrics(memory_used_bytes, memory_budget_bytes, models);
    write_prometheus(stream, &out);
}

pub(super) fn write_prometheus(stream: &mut TcpStream, body: &str) {
    let _ = write!(
        stream,
        "HTTP/1.1 200 OK\r\nContent-Type: text/plain; version=0.0.4; charset=utf-8\r\nContent-Length: {}\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let _ = stream.flush();
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
#[path = "metrics_tests.rs"]
mod tests;
