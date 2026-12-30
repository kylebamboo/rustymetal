use super::tick::{EngineCtx, EngineState, run_admit_phase, step_decode_pass, step_one_prefill};
use super::{JobEvent, SharedScheduler};
use crate::json;
use crate::kvcache::KvCacheConfig;
use crate::nn::LlamaModel;
use crate::random::SamplerChainParams;
use crate::serve::batch_sample::capture_gpu_presamples;
use crate::serve::chat::{ChatRenderConfig, ThoughtProtocol, TokenStreamDecoder};
use crate::serve::http_audio_exact::audio_fixture::build_tiny_causal;
use crate::serve::loop_guard::{GuardPhase, GuardRequest, LoopGuardConfig, LoopGuardState, Wire};
use crate::serve::profile::ServeProfile;
use crate::serve::radix::{ActiveJob, capture_sample_trace, reuse::tests::dummy_job};
use crate::tokenizer::Tokenizer;
use crate::{Array, Device, ExecMode, Result};
use std::sync::{Arc, mpsc};
use std::time::Instant;

const PROTOCOL: ThoughtProtocol = ThoughtProtocol::Inkling2 {
    thought_id: 0, model_id: 2, content_id: None, end_msg_id: 3, end_sample_id: None,
};

struct Fixture {
    model: LlamaModel,
    tok: Tokenizer,
    sched: Arc<SharedScheduler>,
}

impl Fixture {
    fn new(device: Device, slots: usize, paged: bool) -> Result<Self> {
        let mut model = build_tiny_causal(device, None);
        model.exec_mode = ExecMode::Exact;
        let extra_vocab: String = (5..model.config.vocab_size)
            .map(|id| format!(r#","tok{id}":{id}"#))
            .collect();
        let tok = Tokenizer::from_json(&json::parse(&format!(r###"{{
            "pre_tokenizer":{{"type":"WhitespaceSplit"}},
            "model":{{"type":"WordPiece","unk_token":"[UNK]","continuing_subword_prefix":"##",
                "vocab":{{"thought":0,"answer":1,"model":2,"end":3,"[UNK]":4{extra_vocab}}}}}
        }}"###))?)?;
        let render = Arc::new(ChatRenderConfig::build(&tok, false, false, None, None)?);
        let sched = SharedScheduler::new("guard-test".into(), 96, slots, 64, true, None, false, ExecMode::Exact, render);
        sched.set_paged_kv(paged);
        Ok(Self { model, tok, sched })
    }

    fn context(&self, chunk: usize) -> Result<EngineCtx<'_>> {
        EngineCtx::new(
            &self.model, &self.tok, &self.sched, KvCacheConfig::default(),
            chunk, ServeProfile::Auto, None, 0, 0.0, 0.0,
        )
    }
}

fn prefill(
    ctx: &EngineCtx<'_>, cfg: Option<&LoopGuardConfig>, params: &SamplerChainParams,
) -> Result<(EngineState, Vec<mpsc::Receiver<JobEvent>>)> {
    let mut st = EngineState::new(ctx)?;
    let mut reads = Vec::new();
    let mut admit = Vec::new();
    for idx in 0..st.slots.len() {
        let mut job = dummy_job(vec![1]);
        job.req_id = idx as u64 + 1;
        job.seed = idx as u64 + 123;
        job.cache_prompt = false;
        job.max_new = 64;
        job.params = params.clone();
        // The fixture's vocabulary has no XML stop or close marker, so every seed
        // stays in the thought span and supplies a second logit row.
        job.protocol = ThoughtProtocol::XmlThink { prefilled_open: true };
        job.split_reasoning = true;
        job.loop_guard = GuardRequest::resolve(cfg, &json::Json::Null, Wire::OpenAi)
            .map_err(|(_, _, message)| crate::Error::InvalidArgument(message))?;
        let (tx, rx) = mpsc::channel();
        job.tx = tx;
        reads.push(rx);
        admit.push((job, Instant::now()));
    }
    run_admit_phase(ctx, &mut st, Vec::new(), admit);
    for _ in 0..st.slots.len() {
        assert_eq!(step_one_prefill(ctx, &mut st, None), 1);
    }
    assert!(st.slots.iter().all(|slot| slot.active.as_ref().is_some_and(|act| act.next_logits.is_some())));
    Ok((st, reads))
}

fn close_pending(ctx: &EngineCtx<'_>, act: &mut ActiveJob) -> Result<()> {
    act.decoder = TokenStreamDecoder::new(PROTOCOL, true, Vec::new());
    act.decoder.push_token(ctx.tok, &ctx.stop_ids, 0)?;
    assert!(act.decoder.is_in_thought_channel());
    let mut guard = LoopGuardState::new(
        LoopGuardConfig::default(), PROTOCOL, ctx.tok, &ctx.stop_ids, act.job.max_new, None, Some(1),
    )?;
    assert!(guard.on_token(1, true, false).is_some());
    act.loop_guard = Some(guard);
    Ok(())
}

#[test]
fn loop_guard_monitoring_preserves_raw_decode_bits() -> Result<()> {
    let cfg = LoopGuardConfig::default();
    for temperature in [0.0, 0.7] {
        let params = SamplerChainParams { temperature, ..Default::default() };
        for paged in [false, true] {
            let fixture = Fixture::new(Device::Gpu, 2, paged)?;
            let ctx = fixture.context(32)?;
            let run = |cfg| -> Result<_> {
                let (mut st, _reads) = prefill(&ctx, cfg, &params)?;
                assert_eq!(st.paged.is_some(), paged);
                let (_, observations) = capture_gpu_presamples(|| step_decode_pass(&ctx, &mut st, false));
                assert_eq!(observations.len(), 1, "paged={paged}");
                assert_eq!(observations[0].attempted, 2, "paged={paged}");
                assert_eq!(observations[0].rows.len(), 2, "paged={paged}");
                assert!(observations[0].rows.iter().all(|(_, bits, _)| bits.len() == 32));
                for slot in &st.slots {
                    let act = slot.active.as_ref().unwrap();
                    assert_eq!(act.completion_tokens, 2);
                    assert_eq!(act.loop_guard.is_some(), cfg.is_some());
                    if let Some(guard) = act.loop_guard.as_ref() {
                        assert!(act.decoder.is_in_thought_channel());
                        assert!(matches!(guard.phase(), GuardPhase::Monitoring));
                    }
                }
                Ok(observations)
            };
            assert_eq!(run(None)?, run(Some(&cfg))?, "paged={paged}, temperature={temperature}");
        }
        let fixture = Fixture::new(Device::Cpu, 1, false)?;
        let ctx = fixture.context(32)?;
        let run = |cfg| -> Result<_> {
            let (mut st, _reads) = prefill(&ctx, cfg, &params)?;
            let (_, samples) = capture_sample_trace(|| step_decode_pass(&ctx, &mut st, false));
            assert_eq!(samples.len(), 1);
            assert_eq!(samples[0].0.len(), 32);
            Ok(samples)
        };
        assert_eq!(run(None)?, run(Some(&cfg))?, "CPU temperature={temperature}");
    }
    Ok(())
}

#[test]
fn loop_guard_answer_only_gpu_rejects_banned_fallback() -> Result<()> {
    let params = SamplerChainParams { temperature: 0.0, ..Default::default() };
    for paged in [false, true] {
        let fixture = Fixture::new(Device::Gpu, 3, paged)?;
        let ctx = fixture.context(32)?;
        let (mut st, reads) = prefill(&ctx, None, &params)?;
        for (idx, (slot, rx)) in st.slots.iter_mut().zip(&reads).enumerate() {
            for _ in rx.try_iter() {}
            let act = slot.active.as_mut().unwrap();
            close_pending(&ctx, act)?;
            let guard = act.loop_guard.as_mut().unwrap();
            assert_eq!(guard.drain_forced_close(2), [3, 2]);
            assert_eq!(act.ban_open_ids(), [0]);
            act.decoder = TokenStreamDecoder::new(ThoughtProtocol::XmlThink { prefilled_open: false }, false, Vec::new());
            let permissible = if idx == 0 { f32::NEG_INFINITY } else { -0.0 };
            // A second CPU candidate ensures the exhausted GPU slot goes through parallel fallback.
            let device = if idx == 2 { Device::Cpu } else { Device::Gpu };
            let logits = Array::from_slice(&[1.0, permissible], &[2], device)?;
            if idx == 1 {
                let masked = crate::serve::radix::suppress_thought_openers(&logits, &[0])?.unwrap();
                assert_eq!(masked.to_bits()?, [f32::NEG_INFINITY.to_bits(), (-0.0f32).to_bits()]);
            }
            act.next_logits = Some(logits);
        }
        let (_, observations) = capture_gpu_presamples(|| step_decode_pass(&ctx, &mut st, false));
        assert_eq!(observations.len(), 1, "paged={paged}");
        assert_eq!(observations[0].attempted, 2, "paged={paged}");
        assert_eq!(observations[0].rows, vec![(1, vec![1.0f32.to_bits(), (-0.0f32).to_bits()], 1)]);
        assert!(st.slots[0].active.is_none(), "paged={paged}");
        assert_eq!(st.slots[1].active.as_ref().unwrap().completion_tokens, 2);
        let err_events: Vec<_> = reads[0].try_iter().collect();
        assert!(matches!(err_events.as_slice(), [JobEvent::Error { message, .. }]
            if message.contains("no token available after suppressing thought openers")));
        for read in &reads[1..] {
            assert!(read.try_iter().any(|ev| matches!(ev, JobEvent::Delta { content, .. } if content.contains("answer"))));
        }
    }
    Ok(())
}

#[test]
fn loop_guard_protocol_close_mirostat_is_chunk_invariant() -> Result<()> {
    let params = SamplerChainParams { temperature: 0.7, mirostat: 2, mirostat_eta: 0.3, ..Default::default() };
    let fixture = Fixture::new(Device::Cpu, 1, false)?;
    let run = |chunk| -> Result<_> {
        let ctx = fixture.context(chunk)?;
        let (mut st, _reads) = prefill(&ctx, None, &params)?;
        let act = st.slots[0].active.as_mut().unwrap();
        close_pending(&ctx, act)?;
        let before = act.sampler.mirostat_mu.to_bits();
        let before_tokens = act.completion_tokens;
        let expected_ticks = if chunk == 1 { 2 } else { 1 };
        for tick in 0..expected_ticks {
            assert!(st.slots[0].active.as_ref().unwrap().has_pending_close(), "tick={tick}, chunk={chunk}");
            step_decode_pass(&ctx, &mut st, false);
        }
        let act = st.slots[0].active.as_mut().unwrap();
        assert!(matches!(act.loop_guard.as_ref().unwrap().phase(), GuardPhase::AnswerOnly { .. }));
        assert_eq!(act.completion_tokens, before_tokens + 2);
        let mu = act.sampler.mirostat_mu.to_bits();
        assert_eq!(mu, before, "chunk={chunk}");
        let (_, samples) = capture_sample_trace(|| step_decode_pass(&ctx, &mut st, false));
        assert_eq!(samples.len(), 1, "chunk={chunk}");
        Ok((mu, samples))
    };
    assert_eq!(run(32)?, run(1)?);
    Ok(())
}

#[test]
fn loop_guard_answer_only_grammar_chain_checks_each_row() -> Result<()> {
    use crate::grammar::{GrammarActivation, GrammarSession, compile_gbnf};

    let params = SamplerChainParams { temperature: 0.7, mirostat: 2, mirostat_eta: 0.3, ..Default::default() };
    let grammar = compile_gbnf(r#"root ::= "answer" "model""#)?;
    let advance = |mu| reference::ops::add(mu, reference::ops::mul(params.mirostat_eta, params.mirostat_tau));
    for paged in [false, true] {
        let fixture = Fixture::new(Device::Cpu, 1, paged)?;
        for chunk in [32, 1] {
            for exhausted in [true, false] {
                let ctx = fixture.context(chunk)?;
                let (mut st, reads) = prefill(&ctx, None, &params)?;
                assert_eq!(st.paged.is_some(), paged);
                let read = &reads[0];
                for _ in read.try_iter() {}
                let act = st.slots[0].active.as_mut().unwrap();
                close_pending(&ctx, act)?;
                assert_eq!(act.loop_guard.as_mut().unwrap().drain_forced_close(2), [3, 2]);
                assert_eq!(act.ban_open_ids(), [0]);
                act.decoder = TokenStreamDecoder::new(
                    ThoughtProtocol::XmlThink { prefilled_open: false }, false, Vec::new(),
                );
                let vocab = fixture.model.config.vocab_size;
                act.grammar_session = Some(GrammarSession::new(
                    &grammar, GrammarActivation::OnAnswerStart, true, vocab,
                )?);
                act.job.ext.n_probs = Some(0);
                // The second singleton's row is exhausted after bias; the first is finite.
                if exhausted {
                    act.job.ext.logit_bias = vec![(2, f32::NEG_INFINITY)];
                }
                let before = act.completion_tokens;
                let mu_once = advance(act.sampler.mirostat_mu);
                step_decode_pass(&ctx, &mut st, false);
                let act = st.slots[0].active.as_mut().unwrap();
                assert_eq!(act.completion_tokens, before + 1, "paged={paged}, chunk={chunk}");
                assert_eq!(act.sampler.mirostat_mu.to_bits(), mu_once.to_bits());
                let first: Vec<_> = read.try_iter().collect();
                assert!(matches!(first.as_slice(), [JobEvent::Delta { logprobs, .. }]
                    if logprobs.len() == 1 && logprobs[0].id == 1));
                if exhausted {
                    // Inspect the state at the sampling seam before the scheduler drops the slot.
                    let row = act.next_logits.as_ref().unwrap().clone();
                    let err = act.select_token(ctx.tok, st.vocab_trie.as_ref(), &row).unwrap_err();
                    assert!(matches!(&err, crate::Error::InvalidArgument(message)
                        if message == "no token available after suppressing thought openers"));
                    assert_eq!(act.sampler.mirostat_mu.to_bits(), mu_once.to_bits());
                    step_decode_pass(&ctx, &mut st, false);
                    assert!(st.slots[0].active.is_none());
                    let events: Vec<_> = read.try_iter().collect();
                    assert!(matches!(events.as_slice(), [JobEvent::Error { message, .. }]
                        if *message == err.to_string()));
                } else {
                    step_decode_pass(&ctx, &mut st, false);
                    let act = st.slots[0].active.as_ref().unwrap();
                    assert_eq!(act.completion_tokens, before + 2);
                    assert_eq!(act.sampler.mirostat_mu.to_bits(), advance(mu_once).to_bits());
                    let events: Vec<_> = read.try_iter().collect();
                    assert!(matches!(events.as_slice(), [JobEvent::Delta { logprobs, .. }]
                        if logprobs.len() == 1 && logprobs[0].id == 2));
                }
            }
        }
    }
    Ok(())
}
