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

    // 5. Piggyback & Radix-Trunk series on single-model & router Prometheus output.
    sched.metrics.record_piggyback(48, true);
    sched.metrics.record_piggyback(20, false);
    let single = render(&sched);
    for want in [
        "rustymetal:piggyback_steps_total 2\n",
        "rustymetal:piggyback_prefill_tokens_total 68\n",
        "rustymetal:piggyback_tile_capped_total 1\n",
        "rustymetal:decode_stalls_gt30ms_total 2\n",
        "rustymetal:decode_stalls_gt50ms_total 1\n",
        "# TYPE rustymetal:radix_trunk_mma_dispatches_total counter\n",
        "# TYPE rustymetal:radix_trunk_queries_batched_total counter\n",
        "# TYPE rustymetal:radix_trunk_kv_bytes_saved_total counter\n",
        "# TYPE rustymetal:radix_trunk_resident_bytes gauge\n",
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
        "rustymetal:model_radix_trunk_mma_dispatches_total{model=\"desk\"} ",
        "rustymetal:model_radix_trunk_queries_batched_total{model=\"desk\"} ",
        "rustymetal:model_radix_trunk_kv_bytes_saved_total{model=\"desk\"} ",
        "rustymetal:model_radix_trunk_resident_bytes{model=\"desk\"} ",
    ] {
        assert!(router.contains(want), "missing {want:?} in:\n{router}");
    }
}
