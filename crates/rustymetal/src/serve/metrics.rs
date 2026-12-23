//! Prometheus-compatible `GET /metrics` (`--metrics`), mirroring llama.cpp's `llamacpp:*` server
//! metrics under the `rustymetal:` prefix (both prefixes are emitted for drop-in dashboards).

use super::engine::SharedScheduler;
use super::radix::ActiveJob;
use std::fmt::Write as _;
use std::io::Write as _;
use std::net::TcpStream;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// Monotonic server counters updated by the engine thread on request completion.
#[derive(Debug, Default)]
pub struct ServeMetrics {
    enabled: AtomicBool,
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
    piggyback_steps: AtomicU64,
    piggyback_prefill_tokens: AtomicU64,
    piggyback_tile_capped: AtomicU64,
    decode_stalls_gt30ms: AtomicU64,
    decode_stalls_gt50ms: AtomicU64,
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
}

impl ServeMetrics {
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
            rewind_ring_bytes: ld(&self.rewind_ring_bytes),
            piggyback_steps: ld(&self.piggyback_steps),
            piggyback_prefill_tokens: ld(&self.piggyback_prefill_tokens),
            piggyback_tile_capped: ld(&self.piggyback_tile_capped),
            decode_stalls_gt30ms: ld(&self.decode_stalls_gt30ms),
            decode_stalls_gt50ms: ld(&self.decode_stalls_gt50ms),
        }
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
         rustymetal:decode_stalls_gt50ms_total {}",
        ld(&m.rewind_ring_hits),
        ld(&m.rewind_ring_misses),
        ld(&m.rewind_ring_evictions),
        ld(&m.rewind_ring_bytes),
        ld(&m.piggyback_steps),
        ld(&m.piggyback_prefill_tokens),
        ld(&m.piggyback_tile_capped),
        ld(&m.decode_stalls_gt30ms),
        ld(&m.decode_stalls_gt50ms),
    );
    out
}

/// `GET /metrics`: Prometheus text exposition, or `501` unless the server runs with `--metrics`.
#[allow(dead_code)]
pub(super) fn handle_metrics(stream: &mut TcpStream, sched: &SharedScheduler) {
    if !sched.metrics.enabled() {
        let _ = super::http::write_error(stream, 501, "not_supported_error", "metrics are disabled (start the server with --metrics)");
        return;
    }
    let body = render(sched);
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
    let defs: [(&str, &str, &str); 23] = [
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

fn write_prometheus(stream: &mut TcpStream, body: &str) {
    let _ = write!(
        stream,
        "HTTP/1.1 200 OK\r\nContent-Type: text/plain; version=0.0.4; charset=utf-8\r\nContent-Length: {}\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let _ = stream.flush();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mtp::MtpRequestStats;
    use crate::serve::chat::ChatRenderConfig;
    use std::sync::Arc;

    fn test_scheduler(alias: &str) -> Arc<SharedScheduler> {
        SharedScheduler::new(
            alias.into(),
            1024,
            1,
            64,
            false,
            None,
            false,
            crate::ExecMode::Exact,
            Arc::new(ChatRenderConfig {
                use_jinja: false,
                default_template: None,
                tool_use_template: None,
                default_kwargs: Vec::new(),
                is_qwen4: false,
                default_tools_aware: false,
                default_reads_effort: false,
                default_small4_effort: false,
                default_v15_effort: false,
                default_harmony: false,
                default_nemotron: false,
            }),
        )
    }

    #[test]
    fn mtp_avg_accept_len_gauges_zero_before_steps_and_exact_after_completion() {
        let s1 = test_scheduler("alpha");
        let s2 = test_scheduler("beta");

        // Before any MTP steps: 0.0 on snapshot, single-model render, and router render.
        let snap0 = s1.metrics.snapshot(&s1);
        assert_eq!((snap0.mtp_drafted, snap0.mtp_accepted, snap0.mtp_draft_steps), (0, 0, 0));
        assert_eq!(snap0.mtp_avg_accept_len, 0.0);
        let single0 = render(&s1);
        assert!(single0.contains("# TYPE rustymetal:mtp_avg_accept_len gauge\nrustymetal:mtp_avg_accept_len 0\n"), "{single0}");

        // Record completions: alpha 4 steps (8 accepted / 12 proposed -> 1 + 8/4 = 3.0),
        // beta 2 steps (1 accepted / 6 proposed -> 1 + 1/2 = 1.5).
        let mut st1 = MtpRequestStats::default();
        for _ in 0..4 {
            st1.record_step(3, 2);
        }
        s1.metrics.record_mtp_stats(&st1);

        let mut st2 = MtpRequestStats::default();
        st2.record_step(3, 1);
        st2.record_step(3, 0);
        s2.metrics.record_mtp_stats(&st2);

        let snap1 = s1.metrics.snapshot(&s1);
        assert_eq!((snap1.mtp_drafted, snap1.mtp_accepted, snap1.mtp_draft_steps), (12, 8, 4));
        assert_eq!(snap1.mtp_avg_accept_len, 3.0);
        let snap2 = s2.metrics.snapshot(&s2);
        assert_eq!((snap2.mtp_drafted, snap2.mtp_accepted, snap2.mtp_draft_steps), (6, 1, 2));
        assert_eq!(snap2.mtp_avg_accept_len, 1.5);

        let single1 = render(&s1);
        assert!(single1.contains("rustymetal:mtp_avg_accept_len 3\n"), "{single1}");

        // Single-model router compatibility emits unlabeled gauge first, plus per-model gauge.
        let compat_body = render_router_metrics(
            512,
            4096,
            &[("alpha".into(), Some(s1.as_ref()), "ready", true, 512)],
        );
        assert!(compat_body.contains("rustymetal:mtp_avg_accept_len 3\n"), "{compat_body}");
        assert!(compat_body.contains("rustymetal:model_mtp_avg_accept_len{model=\"alpha\"} 3\n"), "{compat_body}");

        // Router metrics: per-model labeled gauges for loaded and unloaded models.
        let router_body = render_router_metrics(
            1024,
            4096,
            &[
                ("alpha".into(), Some(s1.as_ref()), "ready", true, 512),
                ("beta".into(), Some(s2.as_ref()), "ready", true, 512),
                ("idle".into(), None, "unloaded", false, 0),
            ],
        );
        assert!(router_body.contains("# TYPE rustymetal:model_mtp_avg_accept_len gauge\n"), "{router_body}");
        assert!(router_body.contains("rustymetal:model_mtp_avg_accept_len{model=\"alpha\"} 3\n"), "{router_body}");
        assert!(router_body.contains("rustymetal:model_mtp_avg_accept_len{model=\"beta\"} 1.5\n"), "{router_body}");
        assert!(router_body.contains("rustymetal:model_mtp_avg_accept_len{model=\"idle\"} 0\n"), "{router_body}");
    }

    #[test]
    fn last_token_at_excludes_ttft_and_records_decode_stalls_and_piggyback_series() {
        use crate::gguf::{ArrayValue, Header, Value};
        use crate::serve::chat::{ThoughtProtocol, TokenStreamDecoder};
        use crate::serve::engine::GenerationJob;
        use crate::serve::radix::{ActiveJob, emit_verified_token};
        use crate::serve::tools::{ToolFamily, ToolStreamParser};
        use crate::tokenizer::Tokenizer;
        use std::sync::atomic::AtomicBool;
        use std::time::{Duration, Instant};

        // Minimal 4-token byte tokenizer (tok 0 = "a", tok 1 = "b", tok 2 = "c", tok 3 = eos).
        let h = Header {
            version: 3,
            alignment: 32,
            metadata: vec![
                ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
                ("tokenizer.ggml.pre".into(), Value::String("qwen2".into())),
                (
                    "tokenizer.ggml.tokens".into(),
                    Value::Array(ArrayValue::String(vec![
                        "a".into(),
                        "b".into(),
                        "c".into(),
                        "<|endoftext|>".into(),
                    ])),
                ),
                ("tokenizer.ggml.token_type".into(), Value::Array(ArrayValue::I32(vec![1, 1, 1, 3]))),
                ("tokenizer.ggml.merges".into(), Value::Array(ArrayValue::String(vec![]))),
                ("tokenizer.ggml.eos_token_id".into(), Value::U32(3)),
            ],
            tensors: vec![],
            data_start: 32,
        };
        let tok = Tokenizer::from_gguf_header(&h).unwrap();
        let sched = test_scheduler("desk");
        let (tx, _rx) = std::sync::mpsc::channel();
        let long_ago = Instant::now().checked_sub(Duration::from_millis(200)).unwrap_or_else(Instant::now);
        let mut act = ActiveJob {
            job: GenerationJob {
                req_id: 1,
                prompt_tokens: vec![0, 1],
                system_prefix_len: 0,
                history_calls: 0,
                explicit_prefix_len: None,
                cache_prompt: false,
                stream: true,
                protocol: ThoughtProtocol::XmlThink { prefilled_open: false },
                split_reasoning: false,
                max_new: 8,
                params: Default::default(),
                custom_dry_breakers: false,
                seed: 0,
                stop_strings: Vec::new(),
                grammar: None,
                tools: None,
                ext: Default::default(),
                lora: Default::default(),
                media: Vec::new(),
                cancelled: Arc::new(AtomicBool::new(false)),
                tx,
            },
            reused_tokens: 0,
            prefill_pos: 2,
            sys_anchor_at: None,
            shared_anchor_at: None,
            body_anchor_at: None,
            prompt_anchor_at: None,
            next_logits: None,
            pending_token: None,
            sampler: crate::random::SamplerState::new(&Default::default(), Default::default(), &[]),
            completion_tokens: 0,
            decoder: TokenStreamDecoder::new(ThoughtProtocol::XmlThink { prefilled_open: false }, false, Vec::new()),
            emitted_answer: String::new(),
            grammar_session: None,
            tool_parser: ToolStreamParser::new(false, ToolFamily::QwenJson, Vec::new(), 1),
            call_opener: None,
            enqueued_at: long_ago,
            started_at: long_ago,
            prefill_done_at: Some(Instant::now()),
            first_token_at: None,
            last_token_at: None,
            pld_miss: false,
            mtp_stats: Default::default(),
            spec_stats: Default::default(),
        };

        // 1. First verified token initializes last_token_at == first_token_at and MUST NOT count 200ms TTFT as a stall.
        assert!(!emit_verified_token(&tok, &[3], None, 2, &mut act, 0, Some(&sched.metrics)).unwrap());
        assert!(act.first_token_at.is_some());
        assert_eq!(act.last_token_at, act.first_token_at);
        let snap1 = sched.metrics.snapshot(&sched);
        assert_eq!((snap1.decode_stalls_gt30ms, snap1.decode_stalls_gt50ms), (0, 0));

        // 2. Fast second token (10ms) -> still 0 stalls.
        act.last_token_at = Instant::now().checked_sub(Duration::from_millis(10));
        assert!(!emit_verified_token(&tok, &[3], None, 2, &mut act, 1, Some(&sched.metrics)).unwrap());
        let snap2 = sched.metrics.snapshot(&sched);
        assert_eq!((snap2.decode_stalls_gt30ms, snap2.decode_stalls_gt50ms), (0, 0));

        // 3. 35ms ITL -> gt30ms increments only.
        act.last_token_at = Instant::now().checked_sub(Duration::from_millis(35));
        assert!(!emit_verified_token(&tok, &[3], None, 2, &mut act, 2, Some(&sched.metrics)).unwrap());
        let snap3 = sched.metrics.snapshot(&sched);
        assert_eq!((snap3.decode_stalls_gt30ms, snap3.decode_stalls_gt50ms), (1, 0));

        // 4. 55ms ITL -> both gt30ms and gt50ms increment.
        act.last_token_at = Instant::now().checked_sub(Duration::from_millis(55));
        assert!(!emit_verified_token(&tok, &[3], None, 2, &mut act, 0, Some(&sched.metrics)).unwrap());
        let snap4 = sched.metrics.snapshot(&sched);
        assert_eq!((snap4.decode_stalls_gt30ms, snap4.decode_stalls_gt50ms), (2, 1));

        // 5. Piggyback counters + Prometheus single-model & router series.
        sched.metrics.record_piggyback(48, true);
        sched.metrics.record_piggyback(20, false);
        let single = render(&sched);
        for want in [
            "rustymetal:piggyback_steps_total 2\n",
            "rustymetal:piggyback_prefill_tokens_total 68\n",
            "rustymetal:piggyback_tile_capped_total 1\n",
            "rustymetal:decode_stalls_gt30ms_total 2\n",
            "rustymetal:decode_stalls_gt50ms_total 1\n",
        ] {
            assert!(single.contains(want), "missing {want:?} in:\n{single}");
        }
        let router = render_router_metrics(
            512,
            4096,
            &[("desk".into(), Some(sched.as_ref()), "ready", true, 512)],
        );
        for want in [
            "rustymetal:model_piggyback_steps_total{model=\"desk\"} 2\n",
            "rustymetal:model_piggyback_prefill_tokens_total{model=\"desk\"} 68\n",
            "rustymetal:model_piggyback_tile_capped_total{model=\"desk\"} 1\n",
            "rustymetal:model_decode_stalls_gt30ms_total{model=\"desk\"} 2\n",
            "rustymetal:model_decode_stalls_gt50ms_total{model=\"desk\"} 1\n",
        ] {
            assert!(router.contains(want), "missing {want:?} in:\n{router}");
        }
    }
}
