//! Zero-VJP PEFT (LoRA / DoRA / IA³ / DPO), `--grad-checkpoint`, residual-tap PEFT parity,
//! quantized `Q8_0` T1-fusion guards, FD gradient checks, and offloaded-expert fail-closed
//! locking tests for `gpt-oss` (`< 256 MiB` synthetic fixtures).

use super::tier0_unlocks::{
    assert_checkpoint_parity, assert_fd_matches_analytic, gguf_f32_bytes, perturb_adapter,
    rand_vec, write_gguf_file,
};
use super::*;
use rustymetal::dpo::{DpoConfig, DpoTrainer, PreferencePair};
use rustymetal::gguf::{ArrayValue, GgmlType, Gguf, GgufLoadOptions, Value};
use rustymetal::kvcache::KvCacheConfig;
use rustymetal::lora::{Batch, Ia3Config, completion_mask};
use rustymetal::moe::Experts;
use rustymetal::nn::{ArchId, LoraSupport};
use rustymetal::offload::{OffloadMode, OffloadOptions};
use rustymetal::{ExecMode, MatmulImpl};
use std::path::Path;

fn build_synth_gpt_oss(path: &Path, quant_q8_experts: bool) {
    // Use f = 32 when quantized so both d=32 and f=32 are multiples of 32 (eligible for T1 fused Q8_0 MoE).
    let (d, h, hkv, hd, l, v, e, k, f, w) = (32usize, 4, 2, 8, 2, 40, 4, 2, if quant_q8_experts { 32 } else { 24 }, 3);
    let mut rng = Rng::new(0x6770_746f);
    let u = |x: usize| Value::U32(x as u32);
    let md = vec![
        ("general.architecture".into(), Value::String("gpt-oss".into())),
        ("gpt-oss.block_count".into(), u(l)),
        ("gpt-oss.context_length".into(), u(128)),
        ("gpt-oss.embedding_length".into(), u(d)),
        ("gpt-oss.feed_forward_length".into(), u(f)),
        ("gpt-oss.expert_feed_forward_length".into(), u(f)),
        ("gpt-oss.attention.head_count".into(), u(h)),
        ("gpt-oss.attention.head_count_kv".into(), u(hkv)),
        ("gpt-oss.attention.key_length".into(), u(hd)),
        ("gpt-oss.attention.value_length".into(), u(hd)),
        ("gpt-oss.attention.layer_norm_rms_epsilon".into(), Value::F32(1e-5)),
        ("gpt-oss.attention.sliding_window".into(), u(w)),
        ("gpt-oss.rope.freq_base".into(), Value::F32(150_000.0)),
        ("gpt-oss.expert_count".into(), u(e)),
        ("gpt-oss.expert_used_count".into(), u(k)),
        ("gpt-oss.vocab_size".into(), u(v)),
        ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String((0..v).map(|i| format!("t{i}")).collect()))),
    ];
    let mut ts = Vec::new();
    let push_f32 = |ts: &mut Vec<(String, GgmlType, Vec<usize>, Vec<u8>)>, rng: &mut Rng, name: String, shape: Vec<usize>, scale: f32, center: f32| {
        let n = shape.iter().product();
        ts.push((name, GgmlType::F32, shape, gguf_f32_bytes(&rand_vec(rng, n, scale, center))));
    };
    push_f32(&mut ts, &mut rng, "token_embd.weight".into(), vec![v, d], 0.6, 0.0);
    push_f32(&mut ts, &mut rng, "output_norm.weight".into(), vec![d], 0.2, 1.0);
    push_f32(&mut ts, &mut rng, "output.weight".into(), vec![v, d], 0.3, 0.0);
    for i in 0..l {
        let p = |s: &str| format!("blk.{i}.{s}");
        push_f32(&mut ts, &mut rng, p("attn_norm.weight"), vec![d], 0.2, 1.0);
        push_f32(&mut ts, &mut rng, p("attn_q.weight"), vec![h * hd, d], 0.3, 0.0);
        push_f32(&mut ts, &mut rng, p("attn_q.bias"), vec![h * hd], 0.2, 0.0);
        push_f32(&mut ts, &mut rng, p("attn_k.weight"), vec![hkv * hd, d], 0.3, 0.0);
        push_f32(&mut ts, &mut rng, p("attn_k.bias"), vec![hkv * hd], 0.2, 0.0);
        push_f32(&mut ts, &mut rng, p("attn_v.weight"), vec![hkv * hd, d], 0.3, 0.0);
        push_f32(&mut ts, &mut rng, p("attn_v.bias"), vec![hkv * hd], 0.2, 0.0);
        push_f32(&mut ts, &mut rng, p("attn_output.weight"), vec![d, h * hd], 0.25, 0.0);
        push_f32(&mut ts, &mut rng, p("attn_output.bias"), vec![d], 0.2, 0.0);
        push_f32(&mut ts, &mut rng, p("attn_sinks.weight"), vec![h], 1.2, 0.4);
        push_f32(&mut ts, &mut rng, p("post_attention_norm.weight"), vec![d], 0.2, 1.0);
        push_f32(&mut ts, &mut rng, p("ffn_gate_inp.weight"), vec![e, d], 0.4, 0.0);
        push_f32(&mut ts, &mut rng, p("ffn_gate_inp.bias"), vec![e], 0.3, 0.0);
        for (part, shape, scale) in [
            ("gate", vec![e, f, d], 1.5f32),
            ("up", vec![e, f, d], 1.5),
            ("down", vec![e, d, f], 0.3),
        ] {
            let n: usize = shape.iter().product();
            let vals = rand_vec(&mut rng, n, scale, 0.0);
            if quant_q8_experts {
                let raw = reference::gguf_quant::quantize(GgufFormat::Q8_0, &vals, None).unwrap();
                ts.push((p(&format!("ffn_{part}_exps.weight")), GgmlType::Q8_0, shape, raw));
            } else {
                ts.push((p(&format!("ffn_{part}_exps.weight")), GgmlType::F32, shape, gguf_f32_bytes(&vals)));
            }
            let out_dim = if part == "down" { d } else { f };
            push_f32(&mut ts, &mut rng, p(&format!("ffn_{part}_exps.bias")), vec![e, out_dim], 0.25, 0.0);
        }
    }
    write_gguf_file(path, &md, &ts);
}

#[test]
fn gpt_oss_peft_sink_vjp_checkpoint_parity_fd_and_offload_fail_closed() {
    let dir = TmpPath::dir("rmx_tier0_gptoss", "unlock");
    let gguf_path = dir.join("gpt_oss.gguf");
    build_synth_gpt_oss(&gguf_path, false);
    let tokens = [3u32, 11, 27, 5, 19, 34, 8, 22]; // 8 > sliding window 3
    let mask = completion_mask(2, tokens.len());

    // 1. Critical VJP-backed sink-attention & T2 swiglu_oai lowering check (even with Fast + T=16!)
    {
        let mut mf = Gguf::open(&gguf_path, Device::Gpu).unwrap().load_model().unwrap();
        mf.exec_mode = ExecMode::Fast;
        let long: Vec<u32> = (0..16u32).map(|i| (i * 5 + 3) % 40).collect();
        let long_mask = completion_mask(2, long.len());
        mf.adapter = Some(LoraAdapter::new(&mf, LoraConfig { r: 2, alpha: 4.0, seed: 91, ..LoraConfig::default() }).unwrap());
        let params = mf.adapter.as_ref().unwrap().params();
        let mut seen_ops: Vec<(String, usize)> = Vec::new();
        let (l_traced, gs) = value_and_grad(
            |_| {
                let h = mf.hidden_states(&long)?;
                seen_ops = rustymetal::graph_stats(&[&h]);
                lora::loss(&mf, &long, &long_mask)
            },
            &params,
        )
        .unwrap();
        assert!(l_traced.to_vec().unwrap()[0].is_finite());
        assert!(gs.iter().all(|g| g.to_vec().unwrap().iter().all(|x| x.is_finite())));
        let count = |name: &str| seen_ops.iter().find(|(n, _)| n == name).map_or(0, |(_, c)| *c);
        assert_eq!(count("RelSinkAttention"), 2, "traced gpt-oss must lower through VJP-backed RelSinkAttention: {seen_ops:?}");
        assert_eq!(count("FastRelSinkAttention"), 0, "traced gpt-oss must NEVER dispatch FastRelSinkAttention: {seen_ops:?}");
        assert_eq!(count("FastGatherGgufSwiGluOai"), 0, "traced gpt-oss must NEVER dispatch FastGatherGgufSwiGluOai: {seen_ops:?}");
        assert_eq!(count("FastGatherGgufMatmulBias"), 0, "traced gpt-oss must NEVER dispatch FastGatherGgufMatmulBias: {seen_ops:?}");
    }

    // 2. LoRA (attn + switch_mlp experts), DoRA, IA³, DPO: B=0 identity & 0-ULP checkpoint parity
    for dev in [Device::Cpu, Device::Gpu] {
        let mut m = Gguf::open(&gguf_path, dev).unwrap().load_model().unwrap();
        assert_eq!(m.arch_id(), ArchId::GptOss);
        assert_eq!(m.arch_caps().surgery.lora_support, LoraSupport::Full);
        assert!(m.arch_caps().surgery.supports_grad_checkpoint);
        let base_logits = bits(&m.logits_from_hidden(&m.hidden_states(&tokens).unwrap()).unwrap());

        let lcfg = LoraConfig { r: 2, alpha: 4.0, dropout: 0.25, seed: 93, ..LoraConfig::all_linear() };
        m.adapter = Some(LoraAdapter::new(&m, lcfg).unwrap());
        assert_eq!(bits(&m.logits_from_hidden(&m.hidden_states(&tokens).unwrap()).unwrap()), base_logits, "gpt-oss LoRA B=0 identity ({dev:?})");
        perturb_adapter(&mut m, 401, 0.15);
        assert_checkpoint_parity(&mut m, &tokens, &mask, &[1], &format!("gpt-oss all-linear LoRA {dev:?}"));

        let dcfg = LoraConfig { r: 2, alpha: 4.0, use_dora: true, seed: 95, ..LoraConfig::all_linear() };
        m.adapter = Some(LoraAdapter::new(&m, dcfg).unwrap());
        assert_eq!(bits(&m.logits_from_hidden(&m.hidden_states(&tokens).unwrap()).unwrap()), base_logits, "gpt-oss DoRA identity ({dev:?})");
        perturb_adapter(&mut m, 402, 0.1);
        assert_checkpoint_parity(&mut m, &tokens, &mask, &[1], &format!("gpt-oss all-linear DoRA {dev:?}"));

        let icfg = Ia3Config { target_modules: Targets::AllLinear, feedforward_modules: vec!["o_proj".into(), "down_proj".into()], ..Ia3Config::default() };
        m.adapter = Some(LoraAdapter::new_ia3(&m, icfg).unwrap());
        assert_eq!(bits(&m.logits_from_hidden(&m.hidden_states(&tokens).unwrap()).unwrap()), base_logits, "gpt-oss IA3 l=1 identity ({dev:?})");
        perturb_adapter(&mut m, 403, 0.15);
        assert_checkpoint_parity(&mut m, &tokens, &mask, &[1], &format!("gpt-oss all-linear IA3 {dev:?}"));

        // DPO step parity ck=1 vs ck=0 (loss, grad_norm, and every updated adapter parameter bit-exact)
        let pair = PreferencePair::new(2, tokens.to_vec(), vec![3, 11, 2, 14, 29, 7, 16, 33]).unwrap();
        let mut m0 = Gguf::open(&gguf_path, dev).unwrap().load_model().unwrap();
        let mut m1 = Gguf::open(&gguf_path, dev).unwrap().load_model().unwrap();
        m0.adapter = Some(LoraAdapter::new(&m0, LoraConfig { r: 2, alpha: 4.0, seed: 97, ..LoraConfig::default() }).unwrap());
        m1.adapter = Some(LoraAdapter::new(&m1, LoraConfig { r: 2, alpha: 4.0, seed: 97, ..LoraConfig::default() }).unwrap());
        m0.checkpoint_every = 0;
        m1.checkpoint_every = 1;
        let mut tr0 = DpoTrainer::new(&m0, DpoConfig::dpo(0.1), 1e-2, 0.0).unwrap();
        let mut tr1 = DpoTrainer::new(&m1, DpoConfig::dpo(0.1), 1e-2, 0.0).unwrap();
        let s0 = tr0.step_pair(&mut m0, pair.clone()).unwrap();
        let s1 = tr1.step_pair(&mut m1, pair).unwrap();
        assert_eq!(s1.loss.to_bits(), s0.loss.to_bits(), "gpt-oss DPO ck=1 != ck=0 ({dev:?})");
        assert_eq!(s1.grad_norm.to_bits(), s0.grad_norm.to_bits(), "gpt-oss DPO grad_norm ({dev:?})");
        assert_eq!(
            m1.adapter.as_ref().unwrap().params().iter().map(bits).collect::<Vec<_>>(),
            m0.adapter.as_ref().unwrap().params().iter().map(bits).collect::<Vec<_>>(),
            "gpt-oss DPO ck=1 != ck=0 updated params ({dev:?})"
        );
    }

    // 3. Finite-difference gradient check on gpt-oss (`attn_sinks` + SWA + clamped `swiglu_oai`!)
    // Pick the max-abs routed element in each projection (Q, O, Gate, Up, Down) and assert it is
    // strictly nonzero (> 1e-4) so every expert projection's FD test is guaranteed non-vacuous.
    let mut m_fd = Gguf::open(&gguf_path, Device::Cpu).unwrap().load_model().unwrap();
    m_fd.adapter = Some(LoraAdapter::new(&m_fd, LoraConfig { r: 2, alpha: 4.0, seed: 99, ..LoraConfig::all_linear() }).unwrap());
    perturb_adapter(&mut m_fd, 404, 0.12);
    let ps = m_fd.adapter.as_ref().unwrap().params();
    let (_, an) = value_and_grad(|_| lora::loss(&m_fd, &tokens, &mask), &ps).unwrap();
    // Layer 0: Q (0,1), O (6,7), MoE Gate (8,9), Up (10,11), Down (12,13); Layer 1: Q (14,15)
    let mut probes = Vec::new();
    for pi in [0usize, 1, 7, 8, 9, 10, 11, 12, 13, 15] {
        let g = an[pi].to_vec().unwrap();
        let (best_i, best_v) = g
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.abs().total_cmp(&b.abs()))
            .unwrap();
        assert!(best_v.abs() > 1e-4, "gpt-oss FD param {pi} has near-zero slope ({best_v})");
        probes.push((pi, best_i));
    }
    assert_fd_matches_analytic(&mut m_fd, &tokens, &mask, &probes, 5e-3, 2e-2, "gpt-oss FD");

    // 4. Fail-closed `Experts::Offloaded` in `replay_snapshot()` AND expert adapters on offloaded gpt-oss
    let off_opts = OffloadOptions { mode: OffloadMode::Moe, moe_cache_mib: 4, ..OffloadOptions::default() };
    let mut m_off = Gguf::open_with_offload(&gguf_path, Device::Gpu, &off_opts)
        .unwrap()
        .load_model_with_offload(GgufLoadOptions::default(), &off_opts)
        .unwrap();
    assert!(
        m_off.layers.iter().any(|l| matches!(&l.mlp, FeedForward::Moe(m) if matches!(m.down, Experts::Offloaded(_)))),
        "expected gpt-oss MoE layer to be Experts::Offloaded"
    );
    m_off.adapter = Some(LoraAdapter::new(&m_off, LoraConfig { r: 2, alpha: 4.0, seed: 101, ..LoraConfig::default() }).unwrap());
    m_off.checkpoint_every = 1;
    let batch = Batch::single(&tokens, &mask).unwrap();
    let mut tr = LoraTrainer::new(&m_off, 1e-2, 0.0).unwrap();
    let err = tr.step_batch(&mut m_off, &batch).unwrap_err();
    assert_eq!(
        err,
        Error::Unsupported("checkpoint: activation checkpointing is not supported with offloaded MoE experts".into())
    );
    // Expert adapter on offloaded gpt-oss fails closed cleanly
    m_off.checkpoint_every = 0;
    m_off.adapter = Some(LoraAdapter::new(&m_off, LoraConfig { r: 2, alpha: 4.0, seed: 103, ..LoraConfig::all_linear() }).unwrap());
    let exp_err = m_off.hidden_states(&tokens).unwrap_err();
    assert!(
        matches!(exp_err, Error::Unsupported(ref msg) if msg.contains("offloaded gpt-oss MoE experts")),
        "expected offloaded gpt-oss expert refusal, got {exp_err:?}"
    );
}

#[test]
fn gpt_oss_tapped_forward_and_kv_decode_respect_active_peft() {
    let dir = TmpPath::dir("rmx_tier0_gptoss", "tapped_peft");
    let gguf_path = dir.join("gpt_oss_tap.gguf");
    build_synth_gpt_oss(&gguf_path, false);
    let prefill = [3u32, 11, 27, 5, 19, 34];
    let next_tok = [8u32];

    for dev in [Device::Cpu, Device::Gpu] {
        let mut m = Gguf::open(&gguf_path, dev).unwrap().load_model().unwrap();
        let last = m.layers.len() - 1;
        let base_hidden = bits(&m.hidden_states(&prefill).unwrap());

        for (label, use_ia3) in [("LoRA", false), ("IA3", true)] {
            if use_ia3 {
                let icfg = Ia3Config {
                    target_modules: Targets::AllLinear,
                    feedforward_modules: vec!["o_proj".into(), "down_proj".into()],
                    ..Ia3Config::default()
                };
                m.adapter = Some(LoraAdapter::new_ia3(&m, icfg).unwrap());
            } else {
                m.adapter = Some(LoraAdapter::new(&m, LoraConfig { r: 2, alpha: 4.0, seed: 121, ..LoraConfig::all_linear() }).unwrap());
            }
            perturb_adapter(&mut m, if use_ia3 { 502 } else { 501 }, 0.25);

            // Non-vacuity: active adapter genuinely changes hidden states
            let adapted_hidden = bits(&m.hidden_states(&prefill).unwrap());
            assert_ne!(adapted_hidden, base_hidden, "gpt-oss {label} ({dev:?}): adapter must perturb hidden states");

            // hidden_states_at & hidden_states_at_exact final tap == hidden_states bit-exact
            let tap_final = bits(&m.hidden_states_at(&prefill, &[last]).unwrap()[0]);
            assert_eq!(tap_final, adapted_hidden, "gpt-oss {label} ({dev:?}): hidden_states_at != hidden_states");
            let tap_exact = bits(&m.hidden_states_at_exact(&prefill, &[last]).unwrap()[0]);
            assert_eq!(tap_exact, adapted_hidden, "gpt-oss {label} ({dev:?}): hidden_states_at_exact != hidden_states");

            // forward_tapped prefill logits & tap == ordinary forward bit-exact
            let kv_cfg = KvCacheConfig { store_dtype: Some(Dtype::F32), ..Default::default() };
            let mut kv_ord = m.new_cache_with(kv_cfg).unwrap();
            let mut kv_tap = m.new_cache_with(kv_cfg).unwrap();
            let logits_ord = bits(&m.forward(&prefill, &mut kv_ord, false).unwrap());
            let (logits_tap, res_tap) = m.forward_tapped(&prefill, &mut kv_tap, false, last).unwrap();
            assert_eq!(bits(&logits_tap), logits_ord, "gpt-oss {label} ({dev:?}): forward_tapped logits != forward");
            assert_eq!(bits(&res_tap), adapted_hidden, "gpt-oss {label} ({dev:?}): forward_tapped residual != hidden_states");

            // Next-token cached decode after tapped prefill == after ordinary prefill bit-exact
            // (proves forward_tapped committed adapted K/V into kv_tap!)
            let dec_ord = bits(&m.forward(&next_tok, &mut kv_ord, false).unwrap());
            let dec_tap = bits(&m.forward(&next_tok, &mut kv_tap, false).unwrap());
            assert_eq!(dec_tap, dec_ord, "gpt-oss {label} ({dev:?}): post-tap cached decode != ordinary decode");
        }
    }
}

#[test]
fn gpt_oss_quantized_q8_t1_fusion_controls_and_exact_matmul_fast_guard() {
    let dir = TmpPath::dir("rmx_tier0_gptoss", "q8_fusion");
    let gguf_path = dir.join("gpt_oss_q8.gguf");
    build_synth_gpt_oss(&gguf_path, true);
    let decode_tokens = [3u32, 11]; // T = 2 (in 1..=4, decode-eligible for T1 fused Q8_0 MoE)
    let decode_mask = completion_mask(1, decode_tokens.len());

    let mut mf = Gguf::open(&gguf_path, Device::Gpu).unwrap().load_model().unwrap();
    assert!(
        mf.layers.iter().all(|l| matches!(&l.mlp, FeedForward::Moe(m) if matches!(m.down, Experts::Gguf { .. }))),
        "expected Q8_0 gpt-oss experts to load as Experts::Gguf"
    );
    // Attention-only adapter leaves has_exp_lora == [false; 3] so quantized expert fusion is eligible
    // in untraced Fast inference, and must be blocked under tracing or ExecMode::Exact.
    mf.adapter = Some(LoraAdapter::new(&mf, LoraConfig { r: 2, alpha: 4.0, seed: 131, ..LoraConfig::default() }).unwrap());
    let count = |ops: &[(String, usize)], name: &str| ops.iter().find(|(n, _)| n == name).map_or(0, |(_, c)| *c);

    // (a) Positive control: untraced ExecMode::Fast emits both T1 fused Q8_0 MoE primitives
    mf.exec_mode = ExecMode::Fast;
    let h_fast = mf.hidden_states(&decode_tokens).unwrap();
    let fast_ops = rustymetal::graph_stats(&[&h_fast]);
    assert!(count(&fast_ops, "FastGatherGgufSwiGluOai") > 0, "positive control failed (SwiGluOai): {fast_ops:?}");
    assert!(count(&fast_ops, "FastGatherGgufMatmulBias") > 0, "positive control failed (MatmulBias): {fast_ops:?}");

    // (b) Traced ExecMode::Fast emits 0 of both T1 fused MoE primitives and 0 FastRelSinkAttention
    let params = mf.adapter.as_ref().unwrap().params();
    let mut traced_ops: Vec<(String, usize)> = Vec::new();
    let (l_traced, gs) = value_and_grad(
        |_| {
            let h = mf.hidden_states(&decode_tokens)?;
            traced_ops = rustymetal::graph_stats(&[&h]);
            lora::loss(&mf, &decode_tokens, &decode_mask)
        },
        &params,
    )
    .unwrap();
    assert!(l_traced.to_vec().unwrap()[0].is_finite());
    assert!(gs.iter().all(|g| g.to_vec().unwrap().iter().all(|x| x.is_finite())));
    assert_eq!(count(&traced_ops, "RelSinkAttention"), 2, "traced Q8 gpt-oss must use RelSinkAttention: {traced_ops:?}");
    assert_eq!(count(&traced_ops, "FastRelSinkAttention"), 0, "traced Q8 gpt-oss leaked FastRelSinkAttention: {traced_ops:?}");
    assert_eq!(count(&traced_ops, "FastGatherGgufSwiGluOai"), 0, "traced Q8 gpt-oss leaked FastGatherGgufSwiGluOai: {traced_ops:?}");
    assert_eq!(count(&traced_ops, "FastGatherGgufMatmulBias"), 0, "traced Q8 gpt-oss leaked FastGatherGgufMatmulBias: {traced_ops:?}");

    // (c) Untraced ExecMode::Exact + MatmulImpl::Fast emits 0 of both T1 fused MoE primitives
    mf.exec_mode = ExecMode::Exact;
    mf.matmul_impl = MatmulImpl::Fast;
    let h_exact = mf.hidden_states(&decode_tokens).unwrap();
    let exact_ops = rustymetal::graph_stats(&[&h_exact]);
    assert_eq!(count(&exact_ops, "RelSinkAttention"), 2, "Exact+Fast matmul must use RelSinkAttention: {exact_ops:?}");
    assert_eq!(count(&exact_ops, "FastRelSinkAttention"), 0, "Exact+Fast matmul leaked FastRelSinkAttention: {exact_ops:?}");
    assert_eq!(count(&exact_ops, "FastGatherGgufSwiGluOai"), 0, "Exact+Fast matmul leaked FastGatherGgufSwiGluOai: {exact_ops:?}");
    assert_eq!(count(&exact_ops, "FastGatherGgufMatmulBias"), 0, "Exact+Fast matmul leaked FastGatherGgufMatmulBias: {exact_ops:?}");
}
