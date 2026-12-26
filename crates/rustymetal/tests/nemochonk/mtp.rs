//! Inline NemoChonk MTP (`blk.{layers}`) tests (`docs/FP_CONTRACT_NEMOCHONK.md` §5.1, §6):
//! 1. `0-ULP` (`to_bits()`) GPU == CPU for `NemoChonkMtpHead` forward + chained `depth = 3`
//!    (with `ffn_pre_exp_norm` present and omitted, verifying `[e, h]` order and fallback).
//! 2. REAP-pruned mismatched MTP expert count (`trunk = 4`, `mtp = 6`, with and without
//!    `nemochonk.mtp.expert_count`) `0-ULP` GPU == CPU, plus fail-closed inconsistency checks.
//! 3. End-to-end speculative generation (`MtpHeadRef::generate_with_sampler_in`, greedy + sampled,
//!    0-accept / partial-accept / full-accept) `0-ULP` lossless vs non-MTP token-by-token decode
//!    (exercising `gdp_with_steps` rollback and MQA/DSA truncation).
//! 4. Fail-closed loader and cache guards (`nextn_predict_layers = 2`, recurrent MTP, dense MTP,
//!    `ffn_gate_exps.weight` in `blk.{L}`, `hc_*` in `blk.{L}`, `--kv-window`/`--kv-quant`).
//! 5. Resident weight accounting (`skip_mtp` vs loaded), `13.5 KiB/tok` Nano / `19.5 KiB/tok` Flash
//!    `kv_estimate`, and `Q4_K`/`Q8_0` `lm_head` T1 dispatch/parity at `M = 1` and `M = 4`.

use crate::{Rng, TinyNcSpec, build_tiny_nemochonk_gguf, inner_msg};
use rustymetal::gguf::{ArrayValue, GgmlType, Gguf, GgufLoadOptions, Value};
use rustymetal::kvcache::{KvCacheConfig, KvQuant, KvUse};
use rustymetal::mtp::MtpHeadRef;
use rustymetal::nemochonk::{
    DEFAULT_RELU_CLAMP, NEMO_MTP_DEFAULT_K, NemoChonkBlockSpec, NemoChonkConfig,
    NemoChonkDsaConfig, NemoChonkExtra, NemoChonkFfnKind, NemoChonkGdpConfig, NemoChonkMoeConfig,
};
use rustymetal::nn::{Config, Linear};
use rustymetal::random::{DryBreakers, Key, SamplerChainParams, SamplerState};
use rustymetal::{Device, Dtype, ExecMode, GgufFormat, GgufWeight};

fn load_gguf(bytes: &[u8], dev: Device, opts: GgufLoadOptions) -> rustymetal::Result<rustymetal::nn::LlamaModel> {
    let tmp = crate::tmp_path::TmpPath::new("nemochonk-mtp", "gguf");
    std::fs::write(&tmp, bytes).unwrap();
    Gguf::open(&tmp, dev)?.load_model_with(opts)
}

fn load_err(bytes: &[u8]) -> String {
    match load_gguf(bytes, Device::Cpu, GgufLoadOptions::default()) {
        Ok(_) => panic!("expected NemoChonk MTP load failure"),
        Err(e) => inner_msg(e),
    }
}

#[test]
fn nemochonk_mtp_forward_chained_0ulp_with_and_without_pre_exp_norm() {
    let mut logits_with_pre = Vec::new();
    let mut logits_without_pre = Vec::new();

    for include_pre in [true, false] {
        let spec = TinyNcSpec {
            include_mtp: true,
            mtp_include_pre_exp_norm: include_pre,
            weight_ty: GgmlType::BF16,
            ..TinyNcSpec::default()
        };
        let bytes = build_tiny_nemochonk_gguf(&spec, &[], |_, _| {}, &[]);
        let m_cpu = load_gguf(&bytes, Device::Cpu, GgufLoadOptions::default()).unwrap();
        let m_gpu = load_gguf(&bytes, Device::Gpu, GgufLoadOptions::default()).unwrap();

        let head_cpu = match m_cpu.mtp_head().expect("expected inline NemoChonk MTP head") {
            MtpHeadRef::NemoChonk(h) => h,
            _ => panic!("expected MtpHeadRef::NemoChonk"),
        };
        let head_gpu = match m_gpu.mtp_head().expect("expected inline NemoChonk MTP head") {
            MtpHeadRef::NemoChonk(h) => h,
            _ => panic!("expected MtpHeadRef::NemoChonk"),
        };
        assert_eq!(head_cpu.ffn_pre_exp_norm.is_some(), include_pre);
        assert_eq!(m_cpu.mtp_head().unwrap().default_k(), NEMO_MTP_DEFAULT_K);
        assert_eq!(m_cpu.mtp_head().unwrap().max_k(), NEMO_MTP_DEFAULT_K);
        assert_eq!(m_cpu.mtp_head().unwrap().label(), "NemoChonk MTP");
        assert!(m_cpu.arch_caps().spec.supports_mtp_head);

        // Prefill 6 tokens (> dsa_topk = 4 so both causal and sparse DSA paths run in MTP!),
        // then chain 3 MTP steps (m = 1..=3) feeding post-shared_head_norm h_next into step m+1.
        let prompt: &[u32] = &[1, 5, 12, 3, 9, 20];
        let chain_toks: [u32; 3] = [7, 11, 2];

        let run_chain = |model: &rustymetal::nn::LlamaModel, head: &rustymetal::nemochonk::NemoChonkMtpHead| {
            let mut cache = model.new_cache();
            cache.set_mtp_capture(true);
            let _ = model.forward(prompt, &mut cache, true).unwrap();
            let h_all = cache.take_mtp_hidden().expect("trunk must capture post-output_norm [1, T, D]");
            assert_eq!(h_all.shape(), [1, prompt.len(), spec.d]);
            let mut st = head.new_state(KvCacheConfig::default());
            let mut cur_h = head.advance_prefill_chunk(model, None, &h_all, prompt, &mut st).unwrap();
            assert_eq!(st.len(), prompt.len() - 1);

            let mut step_h_bits = Vec::new();
            let mut step_logit_bits = Vec::new();
            for &tok in &chain_toks {
                let (h_next, logits) = head.forward_step(model, &cur_h, &[tok], Some(&mut st), true).unwrap();
                let l = logits.expect("compute_logits=true must emit logits");
                assert_eq!(h_next.shape(), [1, 1, spec.d]);
                assert_eq!(l.shape(), [1, spec.vocab]);
                assert_eq!(l.dtype(), Dtype::F32);
                step_h_bits.push(h_next.to_bits().unwrap());
                step_logit_bits.push(l.to_bits().unwrap());
                cur_h = h_next;
            }
            assert_eq!(st.len(), prompt.len() - 1 + chain_toks.len());
            // O(1) truncation back to verified prompt prefix.
            st.truncate(prompt.len() - 1);
            assert_eq!(st.len(), prompt.len() - 1);
            (step_h_bits, step_logit_bits)
        };

        let (h_cpu, l_cpu) = run_chain(&m_cpu, head_cpu);
        let (h_gpu, l_gpu) = run_chain(&m_gpu, head_gpu);
        assert_eq!(h_gpu, h_cpu, "chained MTP h_next GPU vs CPU mismatch (include_pre={include_pre})");
        assert_eq!(l_gpu, l_cpu, "chained MTP logits GPU vs CPU mismatch (include_pre={include_pre})");

        if include_pre {
            logits_with_pre = l_cpu;
        } else {
            logits_without_pre = l_cpu;
        }
    }
    assert_ne!(
        logits_with_pre, logits_without_pre,
        "ffn_pre_exp_norm present vs omitted (fallback routed=cur) must be observably distinct"
    );
}

#[test]
fn nemochonk_mtp_reap_mismatched_expert_count_0ulp_and_fail_closed() {
    // Trunk REAP-pruned to 4 experts; inline MTP blk.5 preserves 6 experts (with & without metadata).
    for stamp_md in [true, false] {
        let spec = TinyNcSpec {
            n_exp: 4,
            top_k: 2,
            include_mtp: true,
            mtp_n_exp: Some(6),
            ..TinyNcSpec::default()
        };
        let extra_md: Vec<(&str, Value)> = if stamp_md {
            vec![("nemochonk.mtp.expert_count", Value::U32(6))]
        } else {
            Vec::new()
        };
        let bytes = build_tiny_nemochonk_gguf(&spec, &extra_md, |_, _| {}, &[]);
        let m_cpu = load_gguf(&bytes, Device::Cpu, GgufLoadOptions::default()).unwrap();
        let m_gpu = load_gguf(&bytes, Device::Gpu, GgufLoadOptions::default()).unwrap();
        assert_eq!(m_cpu.moe_geometry(), (4, 2), "trunk moe_geometry stays 4/2");

        let h_cpu = match m_cpu.mtp_head().unwrap() {
            MtpHeadRef::NemoChonk(h) => h,
            _ => panic!("expected NemoChonk MTP"),
        };
        let h_gpu = match m_gpu.mtp_head().unwrap() {
            MtpHeadRef::NemoChonk(h) => h,
            _ => panic!("expected NemoChonk MTP"),
        };
        assert_eq!(h_cpu.moe.up.num_experts(), 6, "MTP head must load 6 experts, not trunk's 4");

        let mut c_cpu = m_cpu.new_cache();
        let mut c_gpu = m_gpu.new_cache();
        c_cpu.set_mtp_capture(true);
        c_gpu.set_mtp_capture(true);
        let _ = m_cpu.forward(&[1, 4, 9], &mut c_cpu, true).unwrap();
        let _ = m_gpu.forward(&[1, 4, 9], &mut c_gpu, true).unwrap();
        let hid_cpu = c_cpu.take_mtp_hidden().unwrap();
        let hid_gpu = c_gpu.take_mtp_hidden().unwrap();

        let mut st_cpu = h_cpu.new_state(KvCacheConfig::default());
        let mut st_gpu = h_gpu.new_state(KvCacheConfig::default());
        let (_, l_cpu) = h_cpu.forward_step(&m_cpu, &hid_cpu, &[4, 9, 2], Some(&mut st_cpu), true).unwrap();
        let (_, l_gpu) = h_gpu.forward_step(&m_gpu, &hid_gpu, &[4, 9, 2], Some(&mut st_gpu), true).unwrap();
        assert_eq!(
            l_gpu.unwrap().to_bits().unwrap(),
            l_cpu.unwrap().to_bits().unwrap(),
            "REAP mismatched MTP expert count (stamp_md={stamp_md}) GPU vs CPU must be 0-ULP"
        );
    }

    // Fail-closed REAP metadata mismatch: nemochonk.mtp.expert_count=5 vs tensor dims[2]=6.
    let spec = TinyNcSpec { n_exp: 4, top_k: 2, include_mtp: true, mtp_n_exp: Some(6), ..TinyNcSpec::default() };
    let bad_md = build_tiny_nemochonk_gguf(&spec, &[("nemochonk.mtp.expert_count", Value::U32(5))], |_, _| {}, &[]);
    let err = load_err(&bad_md);
    assert!(err.contains("nemochonk: MTP block 5 expert count mismatch"), "{err}");

    // Fail-closed expert_used_count > mtp_experts (trunk 4, mtp 2, used 3).
    let bad_used_spec = TinyNcSpec { n_exp: 4, top_k: 3, include_mtp: true, mtp_n_exp: Some(2), ..TinyNcSpec::default() };
    let bad_used = build_tiny_nemochonk_gguf(&bad_used_spec, &[], |_, _| {}, &[]);
    let err_used = load_err(&bad_used);
    assert!(err_used.contains("nemochonk: MTP block 5 expert_used_count 3 must be in 1..=2"), "{err_used}");

    // Fail-closed inconsistent exp_probs_b.bias dims vs ffn_up_exps dims[2] (6 vs 4).
    let raw_spec = TinyNcSpec { n_exp: 4, top_k: 2, include_mtp: false, ..TinyNcSpec::default() };
    let mut bad_down_md: Vec<(&str, Value)> = vec![
        ("nemochonk.block_count", Value::U32(6)),
        ("nemochonk.nextn_predict_layers", Value::U32(1)),
        ("nemochonk.attention.head_count_kv", Value::Array(ArrayValue::U32(vec![0, 0, 1, 0, 1, 1]))),
        ("nemochonk.feed_forward_length", Value::Array(ArrayValue::U32(vec![0, 32, 0, 0, 0, 0]))),
        ("nemochonk.expert_feed_forward_length", Value::Array(ArrayValue::U32(vec![0, 0, 32, 0, 32, 32]))),
    ];
    let bad_inconsistent = build_tiny_nemochonk_gguf(
        &raw_spec,
        &bad_down_md,
        |_, _| {},
        &[
            ("blk.5.ffn_up_exps.weight", vec![16, 32, 6], GgmlType::F32, vec![0.1; 6 * 32 * 16]),
            ("blk.5.ffn_down_exps.weight", vec![32, 16, 4], GgmlType::F32, vec![0.1; 4 * 16 * 32]),
            ("blk.5.ffn_gate_inp.weight", vec![32, 6], GgmlType::F32, vec![0.1; 6 * 32]),
            ("blk.5.exp_probs_b.bias", vec![6], GgmlType::F32, vec![0.0; 6]),
        ],
    );
    let err_inc = load_err(&bad_inconsistent);
    assert!(err_inc.contains("inconsistent expert count in \"blk.5.ffn_down_exps.weight\""), "{err_inc}");
    bad_down_md.clear();
}

#[test]
fn nemochonk_mtp_speculative_decode_0ulp_lossless_greedy_sampled_and_acceptance_regimes() {
    // Case A: General random tiny model (exercises 0-accept and partial-accept + sparse DSA t_k > 4).
    let spec = TinyNcSpec { include_mtp: true, dsa_topk: 4, ..TinyNcSpec::default() };
    let bytes = build_tiny_nemochonk_gguf(&spec, &[], |_, _| {}, &[]);
    let model = load_gguf(&bytes, Device::Gpu, GgufLoadOptions::default()).unwrap();
    let head = model.mtp_head().expect("inline MTP head loaded");
    let prompt: &[u32] = &[1, 5, 12, 3, 9]; // len=5 > dsa_topk=4

    for (label, params) in [
        ("greedy", SamplerChainParams::default()),
        (
            "sampled",
            SamplerChainParams {
                temperature: 0.85,
                top_k: 16,
                top_p: 0.9,
                ..SamplerChainParams::default()
            },
        ),
    ] {
        let max_new = 10usize;
        let key = Key::new(0xA1B2_C3D4);

        let mut c_base = model.new_cache();
        let mut s_base = SamplerState::new(&params, DryBreakers::default(), prompt);
        let base_toks = model
            .generate_with_sampler_in(&mut c_base, prompt, max_new, &[], &params, &mut s_base, key, &mut |_| {})
            .unwrap();

        let mut c_mtp = model.new_cache();
        let mut mtp_st = head.new_state(KvCacheConfig::default()).unwrap();
        let mut s_mtp = SamplerState::new(&params, DryBreakers::default(), prompt);
        let (mtp_toks, _accepted, proposed) = head
            .generate_with_sampler_min_accept_in(
                &model,
                &mut c_mtp,
                &mut mtp_st,
                prompt,
                max_new,
                &[],
                &params,
                &mut s_mtp,
                key,
                3,
                0.0, // keep K=3 active across all steps on random weights
                &mut |_| {},
            )
            .unwrap();

        assert!(proposed > 0, "{label}: MTP must propose draft tokens");
        assert_eq!(mtp_toks, base_toks, "{label}: MTP tokens must match unaccelerated decode exactly");
        assert_eq!(
            c_mtp.len() + 1,
            c_base.len(),
            "{label}: generate_generic_with_sampler_in leaves final emitted token un-forwarded"
        );

        // Advance c_mtp by the final emitted token, then probe one more token to prove GDP-3
        // (conv + S) and MQA/DSA caches match non-MTP token-by-token decode 0-ULP!
        let last_emitted = *mtp_toks.last().unwrap();
        let _ = model.forward(&[last_emitted], &mut c_mtp, true).unwrap();
        assert_eq!(c_mtp.len(), c_base.len());
        let probe_tok = 3u32;
        let next_base = model.forward(&[probe_tok], &mut c_base, true).unwrap().to_bits().unwrap();
        let next_mtp = model.forward(&[probe_tok], &mut c_mtp, true).unwrap().to_bits().unwrap();
        assert_eq!(
            next_mtp, next_base,
            "{label}: post-speculative KV/GDP/DSA state must match non-MTP 0-ULP"
        );
    }

    // Case B: Partial-acceptance model (4/6 accepted: exercises both full-step & partial-step rollback).
    let partial_bytes = build_tiny_nemochonk_gguf(
        &spec,
        &[],
        |name, data| {
            if name == "output.weight" {
                let d = spec.d;
                for v in 0..spec.vocab {
                    let val = if v == 7 { 2.5 } else { -0.05 };
                    for j in 0..d {
                        data[v * d + j] = val;
                    }
                }
            }
            if name == "output_norm.weight" || name == "blk.5.nextn.shared_head_norm.weight" {
                data.fill(1.0);
            }
        },
        &[],
    );
    let partial_model = load_gguf(&partial_bytes, Device::Gpu, GgufLoadOptions::default()).unwrap();
    let partial_head = partial_model.mtp_head().unwrap();
    let greedy = SamplerChainParams::default();
    let mut c_p_base = partial_model.new_cache();
    let mut s_p_base = SamplerState::new(&greedy, DryBreakers::default(), prompt);
    let base_p = partial_model
        .generate_with_sampler_in(&mut c_p_base, prompt, 8, &[], &greedy, &mut s_p_base, Key::new(1), &mut |_| {})
        .unwrap();
    let mut c_p_mtp = partial_model.new_cache();
    let mut st_p = partial_head.new_state(KvCacheConfig::default()).unwrap();
    let mut s_p_mtp = SamplerState::new(&greedy, DryBreakers::default(), prompt);
    let (mtp_p, acc_p, prop_p) = partial_head
        .generate_with_sampler_min_accept_in(
            &partial_model,
            &mut c_p_mtp,
            &mut st_p,
            prompt,
            8,
            &[],
            &greedy,
            &mut s_p_mtp,
            Key::new(1),
            3,
            0.0,
            &mut |_| {},
        )
        .unwrap();
    assert_eq!(mtp_p, base_p, "partial-accept MTP tokens must match baseline");
    assert!(acc_p > 0 && acc_p < prop_p, "expected partial acceptance (0 < acc < prop), got {acc_p}/{prop_p}");
    let _ = partial_model.forward(&[*mtp_p.last().unwrap()], &mut c_p_mtp, true).unwrap();
    assert_eq!(
        partial_model.forward(&[7], &mut c_p_mtp, true).unwrap().to_bits().unwrap(),
        partial_model.forward(&[7], &mut c_p_base, true).unwrap().to_bits().unwrap(),
        "partial-accept post-decode state must match 0-ULP"
    );

    // Case C: Full-acceptance model (positive hidden + output.weight row 7 -> 100% 3/3 accept).
    let full_bytes = build_tiny_nemochonk_gguf(
        &spec,
        &[],
        |name, data| {
            if name == "token_embd.weight" || name == "blk.5.nextn.eh_proj.weight" {
                data.fill(0.5);
            } else if name.ends_with("attn_output.weight")
                || name.ends_with("ffn_down.weight")
                || name.ends_with("ffn_latent_up.weight")
                || name.ends_with("ffn_down_shexp.weight")
            {
                data.fill(0.0);
            } else if name == "output.weight" {
                let d = spec.d;
                for v in 0..spec.vocab {
                    let val = if v == 7 { 2.5 } else { -0.05 };
                    for j in 0..d {
                        data[v * d + j] = val;
                    }
                }
            } else if name == "output_norm.weight" || name == "blk.5.nextn.shared_head_norm.weight" {
                data.fill(1.0);
            }
        },
        &[],
    );
    let hi_model = load_gguf(&full_bytes, Device::Gpu, GgufLoadOptions::default()).unwrap();
    let hi_head = hi_model.mtp_head().unwrap();
    let mut c_hi_base = hi_model.new_cache();
    let mut s_hi_base = SamplerState::new(&greedy, DryBreakers::default(), prompt);
    let base_hi = hi_model
        .generate_with_sampler_in(&mut c_hi_base, prompt, 8, &[], &greedy, &mut s_hi_base, Key::new(1), &mut |_| {})
        .unwrap();

    let mut c_hi_mtp = hi_model.new_cache();
    let mut st_hi = hi_head.new_state(KvCacheConfig::default()).unwrap();
    let mut s_hi_mtp = SamplerState::new(&greedy, DryBreakers::default(), prompt);
    let (mtp_hi, accepted_hi, proposed_hi) = hi_head
        .generate_with_sampler_min_accept_in(
            &hi_model,
            &mut c_hi_mtp,
            &mut st_hi,
            prompt,
            8,
            &[],
            &greedy,
            &mut s_hi_mtp,
            Key::new(1),
            3,
            0.0,
            &mut |_| {},
        )
        .unwrap();
    assert_eq!(mtp_hi, base_hi, "full-accept MTP tokens must match baseline");
    assert!(accepted_hi >= 3 && accepted_hi == proposed_hi, "expected full acceptance, got {accepted_hi}/{proposed_hi}");
    let _ = hi_model.forward(&[*mtp_hi.last().unwrap()], &mut c_hi_mtp, true).unwrap();
    let hi_next_base = hi_model.forward(&[7], &mut c_hi_base, true).unwrap().to_bits().unwrap();
    let hi_next_mtp = hi_model.forward(&[7], &mut c_hi_mtp, true).unwrap().to_bits().unwrap();
    assert_eq!(hi_next_mtp, hi_next_base, "full-accept post-decode state must match 0-ULP");
}

#[test]
fn nemochonk_mtp_fail_closed_refusals_and_accounting() {
    let spec = TinyNcSpec { include_mtp: true, ..TinyNcSpec::default() };

    // 1. nextn_predict_layers = 2 -> verbatim pinned string.
    let bad_n = build_tiny_nemochonk_gguf(
        &spec,
        &[
            ("nemochonk.block_count", Value::U32(7)),
            ("nemochonk.nextn_predict_layers", Value::U32(2)),
        ],
        |_, _| {},
        &[],
    );
    assert_eq!(load_err(&bad_n), "nemochonk: unsupported nextn_predict_layers 2 (expected 0 or 1)");

    // 2. Recurrent MTP block (head_count_kv[5] == 0) -> verbatim pinned string.
    let bad_recr = build_tiny_nemochonk_gguf(
        &spec,
        &[("nemochonk.attention.head_count_kv", Value::Array(ArrayValue::U32(vec![0, 0, 1, 0, 1, 0])))],
        |_, _| {},
        &[],
    );
    assert_eq!(load_err(&bad_recr), "nemochonk: MTP block 5 must be Sparse-MQA + MoE");

    // 3. Dense MTP block (feed_forward_length[5] > 0, expert_feed_forward_length[5] == 0) -> verbatim pinned string.
    let bad_dense = build_tiny_nemochonk_gguf(
        &spec,
        &[
            ("nemochonk.feed_forward_length", Value::Array(ArrayValue::U32(vec![0, 32, 0, 0, 0, 32]))),
            ("nemochonk.expert_feed_forward_length", Value::Array(ArrayValue::U32(vec![0, 0, 32, 0, 32, 0]))),
        ],
        |_, _| {},
        &[],
    );
    assert_eq!(load_err(&bad_dense), "nemochonk: MTP block 5 must be Sparse-MQA + MoE");

    // 4. ffn_gate_exps.weight in blk.{L} -> verbatim pinned string.
    let bad_gate = build_tiny_nemochonk_gguf(
        &spec,
        &[],
        |_, _| {},
        &[(
            "blk.5.ffn_gate_exps.weight",
            vec![spec.latent, spec.ff_exp, spec.n_exp],
            GgmlType::F32,
            vec![0.0; spec.n_exp * spec.ff_exp * spec.latent],
        )],
    );
    assert_eq!(
        load_err(&bad_gate),
        "nemochonk: block 5 unexpected ffn_gate_exps.weight (2-matrix up/down MoE only)"
    );

    // 5. Forbidden hc_* tensor in blk.{L} -> refused as unknown tensor.
    let bad_hc = build_tiny_nemochonk_gguf(
        &spec,
        &[],
        |_, _| {},
        &[("blk.5.hc_attn_read.weight", vec![3], GgmlType::F32, vec![0.3, 0.3, 0.4])],
    );
    assert!(load_err(&bad_hc).contains("blk.5.hc_attn_read.weight"));

    // 5b. All-GDP trunk with h0 == 0 or kv0 != 1 on MTP block -> refused verbatim.
    let bad_h0 = build_tiny_nemochonk_gguf(
        &spec,
        &[
            ("nemochonk.attention.head_count", Value::Array(ArrayValue::U32(vec![0, 0, 0, 0, 0, 0]))),
            ("nemochonk.attention.head_count_kv", Value::Array(ArrayValue::U32(vec![0, 0, 0, 0, 0, 1]))),
        ],
        |_, _| {},
        &[],
    );
    assert_eq!(load_err(&bad_h0), "nemochonk: MTP block 5 must be Sparse-MQA + MoE");
    let bad_kv0 = build_tiny_nemochonk_gguf(
        &spec,
        &[
            ("nemochonk.attention.head_count", Value::Array(ArrayValue::U32(vec![0, 0, 0, 0, 0, 4]))),
            ("nemochonk.attention.head_count_kv", Value::Array(ArrayValue::U32(vec![0, 0, 0, 0, 0, 2]))),
        ],
        |_, _| {},
        &[],
    );
    assert_eq!(load_err(&bad_kv0), "nemochonk: MTP block 5 must be Sparse-MQA + MoE");

    // 5c. Explicit 0 in per-layer expert_used_count[il] fails closed (never falls back to trunk top_k).
    let bad_used0 = build_tiny_nemochonk_gguf(
        &spec,
        &[("nemochonk.expert_used_count", Value::Array(ArrayValue::U32(vec![0, 0, 2, 0, 2, 0])))],
        |_, _| {},
        &[],
    );
    assert_eq!(
        load_err(&bad_used0),
        format!("nemochonk: MTP block 5 expert_used_count 0 must be in 1..={}", spec.n_exp)
    );

    // 6. Resident weight accounting (skip_mtp vs loaded) + MTP cache refusal on window/quant.
    let bytes = build_tiny_nemochonk_gguf(&spec, &[], |_, _| {}, &[]);
    let mut m_mtp = load_gguf(&bytes, Device::Cpu, GgufLoadOptions::default()).unwrap();
    let m_skip = load_gguf(&bytes, Device::Cpu, GgufLoadOptions { skip_mtp: true, ..Default::default() }).unwrap();
    assert!(m_mtp.mtp_head().is_some());
    assert!(m_skip.mtp_head().is_none());
    assert_eq!(
        m_mtp.nemochonk.as_ref().unwrap().arrays().len(),
        m_skip.nemochonk.as_ref().unwrap().arrays().len(),
        "NemoChonkExtra::arrays() must walk trunk only (MTP arrays walked solely by mtp::head_arrays)"
    );
    assert!(
        m_mtp.weight_bytes() > m_skip.weight_bytes(),
        "loaded inline MTP weights must be included in weight_bytes ({} vs {})",
        m_mtp.weight_bytes(),
        m_skip.weight_bytes()
    );
    let head = m_mtp.mtp_head().unwrap();
    let w_err = inner_msg(
        head.new_state(KvCacheConfig { window: Some(8), ..Default::default() })
            .err()
            .unwrap(),
    );
    assert_eq!(w_err, "NemoChonk Sparse-MQA + DSA does not support --kv-window or --kv-quant cache overrides");
    let q_err = inner_msg(
        head.new_state(KvCacheConfig { quant: Some(KvQuant::Q8), ..Default::default() })
            .err()
            .unwrap(),
    );
    assert_eq!(q_err, "NemoChonk Sparse-MQA + DSA does not support --kv-window or --kv-quant cache overrides");

    // 7. KV + DSA memory accounting with inline MTP loaded: Nano = 13.5 KiB/tok (13824 B/tok), Flash = 19.5 KiB/tok (19968 B/tok).
    let reconfigure = |model: &mut rustymetal::nn::LlamaModel,
                       n_blocks: usize,
                       n_attn: usize,
                       gdp_h: usize,
                       dsa_h: usize,
                       d: usize,
                       mtp: Option<Box<rustymetal::nemochonk::NemoChonkMtpHead>>| {
        let blocks = (0..n_blocks)
            .map(|i| NemoChonkBlockSpec { is_gdp: i >= n_attn, ffn: Some(NemoChonkFfnKind::Moe(4096)) })
            .collect();
        let nc = NemoChonkConfig {
            num_streams: 3,
            blocks,
            gdp: NemoChonkGdpConfig {
                num_groups: gdp_h, num_heads: gdp_h, k_head_dim: 128, v_head_dim: 64, conv_kernel: 4, num_householder: 3, decay_min: None,
            },
            dsa: NemoChonkDsaConfig { num_heads: dsa_h, head_dim: 128, top_k: 2048, norm_eps: 1e-6 },
            moe: NemoChonkMoeConfig {
                num_experts: 512, num_experts_per_tok: 10, latent_size: 768, shared_experts: 1,
                norm_topk_prob: true, routed_scale: 3.16, router_bias_space: "score".into(), relu_clamp: DEFAULT_RELU_CLAMP,
            },
            unemb_logits_in_fp32: true,
        };
        model.config = Config {
            hidden_size: d, num_layers: n_blocks, num_heads: 16, num_kv_heads: 1, head_dim: 256,
            intermediate_size: 4096, vocab_size: 262_144, rms_norm_eps: 1e-5, rope_theta: 10000.0,
            rope_scaling: rustymetal::rope::Scaling::None, tie_word_embeddings: Some(false),
            quantization: None, moe: None, hybrid: None, language_model_prefix: false,
            layer_attn: None, attn_temp_scale: None, sliding_window: None,
        };
        model.nemochonk = Some(Box::new(NemoChonkExtra { config: nc, head_read: [0.33; 3], layers: Vec::new(), mtp }));
    };

    let mtp_head = m_mtp.nemochonk.as_mut().unwrap().mtp.take().unwrap();
    reconfigure(&mut m_mtp, 40, 8, 24, 4, 3072, Some(mtp_head));
    let est_nano_mtp = m_mtp.kv_estimate(1, 1024, &KvCacheConfig::default(), KvUse::PromptThenDecode);
    assert_eq!(est_nano_mtp.bytes_per_token, 13_824, "Nano w/ MTP must be 13.5 KiB/tok (12.0 + 1.5)");

    let mtp_head = m_mtp.nemochonk.as_mut().unwrap().mtp.take().unwrap();
    reconfigure(&mut m_mtp, 52, 12, 40, 8, 5632, Some(mtp_head));
    let est_flash_mtp = m_mtp.kv_estimate(1, 1024, &KvCacheConfig::default(), KvUse::PromptThenDecode);
    assert_eq!(est_flash_mtp.bytes_per_token, 19_968, "Flash w/ MTP must be 19.5 KiB/tok (18.0 + 1.5)");
}

#[test]
fn nemochonk_mtp_q4k_and_q8_0_lm_head_t1_dispatch_and_parity_m1_m4() {
    // End-to-end NemoChonk + inline MTP with K = 256 (K % 256 == 0) and Q4_K / Q8_0 `lm_head`:
    // verifies T1 Fast vs T2 Exact parity on M = 1 (single-token decode & MTP draft) and
    // M = 4 (3-draft speculative verify `forward_speculative`), plus pre-lm_head last_only slicing.
    let spec = TinyNcSpec {
        d: 256,
        vocab: 128,
        h_mqa: 4,
        hkv_mqa: 1,
        hd_mqa: 64,
        gdp_h: 2,
        gdp_dk: 16,
        gdp_dv: 8,
        dsa_h: 4,
        dsa_d: 16,
        dsa_topk: 4,
        n_exp: 4,
        top_k: 2,
        latent: 32,
        ff_dense: 64,
        ff_exp: 64,
        include_mtp: true,
        ..TinyNcSpec::default()
    };
    let bytes = build_tiny_nemochonk_gguf(&spec, &[], |_, _| {}, &[]);
    let mut rng = Rng::new(0x4148_4EAD);
    let lm_f32 = rng.vec(spec.vocab * spec.d, 0.15);

    for (fmt, k_m1, k_m4) in [
        (GgufFormat::Q4K, "t1_gguf_q4k_qmv_nr6_sg2_f32", "t1_gguf_qmv_m4_q4_k_f32"),
        (GgufFormat::Q8_0, "t1_gguf_q80_qmv_nr3_sg4_f32", "t1_gguf_qmv_m4_q8_0_f32"),
    ] {
        // Confirm target T1 pipelines compile and exist for full NemoChonk lm_head shapes.
        let ctx = rustymetal::context().unwrap();
        ctx.pipeline(k_m1).unwrap();
        ctx.pipeline(k_m4).unwrap();

        let mut raw = Vec::new();
        for row in lm_f32.chunks_exact(spec.d) {
            raw.extend_from_slice(&reference::gguf_quant::quantize(fmt, row, None).unwrap());
        }
        let w_gpu = GgufWeight::from_blocks(&raw, fmt, &[spec.vocab, spec.d], Device::Gpu).unwrap();

        let mut model = load_gguf(&bytes, Device::Gpu, GgufLoadOptions::default()).unwrap();
        model.lm_head = Some(Linear::Gguf { w: w_gpu, bias: None });

        // Compare T2 Exact vs T1 Fast on M = 1 (last_only decode & MTP step) and M = 4 (spec verify).
        let mut run_mode = |mode: ExecMode| {
            model.exec_mode = mode;
            let mut c = model.new_cache();
            c.set_mtp_capture(true);
            let logits_m1 = model.forward(&[1, 5, 12], &mut c, true).unwrap();
            assert_eq!(logits_m1.shape(), [1, spec.vocab], "last_only must slice to M=1 before lm_head");
            let h_all = c.take_mtp_hidden().unwrap();
            let head = match model.mtp_head().unwrap() {
                MtpHeadRef::NemoChonk(h) => h,
                _ => panic!("expected NemoChonk MTP"),
            };
            let mut st = head.new_state(KvCacheConfig::default());
            let last_h = head.advance_prefill_chunk(&model, None, &h_all, &[1, 5, 12], &mut st).unwrap();
            let (_, mtp_m1) = head.forward_step(&model, &last_h, &[7], Some(&mut st), true).unwrap();
            let logits_m4 = c.forward_speculative(&model, &[7, 9, 11, 13]).unwrap();
            assert_eq!(logits_m4.shape(), [4, spec.vocab]);
            (
                logits_m1.to_vec().unwrap(),
                mtp_m1.unwrap().to_vec().unwrap(),
                logits_m4.to_vec().unwrap(),
            )
        };
        let (ex_m1, ex_mtp, ex_m4) = run_mode(ExecMode::Exact);
        let (fa_m1, fa_mtp, fa_m4) = run_mode(ExecMode::Fast);
        reference::check::assert_max_diff_le(&fa_m1, &ex_m1, 2e-2, &format!("{fmt:?} decode M=1"));
        reference::check::assert_max_diff_le(&fa_mtp, &ex_mtp, 2e-2, &format!("{fmt:?} MTP M=1"));
        reference::check::assert_max_diff_le(&fa_m4, &ex_m4, 2e-2, &format!("{fmt:?} verify M=4"));
    }
}

#[test]
fn nemochonk_external_mtp_sidecar_0ulp_parity_reap_and_refusals() {
    use rustymetal::nemochonk::mtp_sidecar::{attach_mtp_sidecar, precheck_mtp_model};

    // 1. Trunk (nextn_predict_layers=0) + external sidecar (both blk.0 and blk.5 layouts) matches
    //    inline MTP and unaccelerated decode 0-ULP on GPU & CPU, and preserves weight/KV accounting.
    let spec_inline = TinyNcSpec { include_mtp: true, weight_ty: GgmlType::BF16, ..TinyNcSpec::default() };
    let spec_trunk = TinyNcSpec { include_mtp: false, weight_ty: GgmlType::BF16, ..TinyNcSpec::default() };
    let inline_bytes = build_tiny_nemochonk_gguf(&spec_inline, &[], |_, _| {}, &[]);
    let trunk_bytes = build_tiny_nemochonk_gguf(&spec_trunk, &[], |_, _| {}, &[]);
    let trunk_path = crate::tmp_path::TmpPath::new("nc-trunk", "trunk.gguf");
    let inline_path = crate::tmp_path::TmpPath::new("nc-inline", "inline.gguf");
    std::fs::write(&trunk_path, &trunk_bytes).unwrap();
    std::fs::write(&inline_path, &inline_bytes).unwrap();

    let m_inline_gpu = load_gguf(&inline_bytes, Device::Gpu, GgufLoadOptions::default()).unwrap();
    let prompt: &[u32] = &[1, 5, 12, 3, 9];
    let greedy = SamplerChainParams::default();
    let sampled = SamplerChainParams { temperature: 0.85, top_k: 16, top_p: 0.9, ..Default::default() };

    for blk_idx in [0usize, 5] {
        let sc_bytes = crate::build_tiny_nemochonk_mtp_sidecar_gguf(&spec_trunk, blk_idx, &[], &[]);
        let sc_path = crate::tmp_path::TmpPath::new(&format!("nc-sidecar-b{blk_idx}"), "sidecar.gguf");
        std::fs::write(&sc_path, &sc_bytes).unwrap();
        precheck_mtp_model(&trunk_path, &sc_path, false).unwrap();

        let mut m_cpu = Gguf::open(&trunk_path, Device::Cpu).unwrap().load_model_with(GgufLoadOptions::default()).unwrap();
        let mut m_gpu = Gguf::open(&trunk_path, Device::Gpu).unwrap().load_model_with(GgufLoadOptions::default()).unwrap();
        assert!(m_gpu.mtp_head().is_none());
        let base_weights = m_gpu.weight_bytes();
        attach_mtp_sidecar(&mut m_cpu, &sc_path).unwrap();
        attach_mtp_sidecar(&mut m_gpu, &sc_path).unwrap();
        assert!(m_gpu.weight_bytes() > base_weights);
        assert_eq!(m_gpu.weight_bytes(), m_inline_gpu.weight_bytes(), "external sidecar weight accounting must match inline");
        assert_eq!(m_gpu.effective_mtp_draft_k(None), NEMO_MTP_DEFAULT_K);
        assert_eq!(
            m_gpu.kv_estimate(1, 512, &KvCacheConfig::default(), KvUse::PromptThenDecode).bytes_per_token,
            m_inline_gpu.kv_estimate(1, 512, &KvCacheConfig::default(), KvUse::PromptThenDecode).bytes_per_token,
        );

        for params in [&greedy, &sampled] {
            let key = Key::new(0xBEEF_1234);
            let mut c_base = m_gpu.new_cache();
            let mut s_base = SamplerState::new(params, DryBreakers::default(), prompt);
            let base_toks = m_gpu.generate_with_sampler_in(&mut c_base, prompt, 8, &[], params, &mut s_base, key, &mut |_| {}).unwrap();

            let run_mtp = |m: &rustymetal::nn::LlamaModel| {
                let head = m.mtp_head().unwrap();
                let mut c = m.new_cache();
                let mut st = head.new_state(KvCacheConfig::default()).unwrap();
                let mut s = SamplerState::new(params, DryBreakers::default(), prompt);
                let (toks, _, prop) = head.generate_with_sampler_min_accept_in(
                    m, &mut c, &mut st, prompt, 8, &[], params, &mut s, key, 3, 0.0, &mut |_| {},
                ).unwrap();
                assert!(prop > 0);
                let _ = m.forward(&[*toks.last().unwrap()], &mut c, true).unwrap();
                let probe = m.forward(&[3], &mut c, true).unwrap().to_bits().unwrap();
                (toks, probe)
            };
            let (gpu_toks, gpu_bits) = run_mtp(&m_gpu);
            let (cpu_toks, cpu_bits) = run_mtp(&m_cpu);
            let (inl_toks, inl_bits) = run_mtp(&m_inline_gpu);
            let base_bits = m_gpu.forward(&[3], &mut c_base, true).unwrap().to_bits().unwrap();
            assert_eq!(gpu_toks, base_toks);
            assert_eq!(gpu_toks, cpu_toks);
            assert_eq!(gpu_toks, inl_toks);
            assert_eq!(gpu_bits, cpu_bits, "blk.{blk_idx}: external sidecar GPU == CPU 0-ULP");
            assert_eq!(gpu_bits, inl_bits, "blk.{blk_idx}: external sidecar == inline MTP 0-ULP");
            assert_eq!(gpu_bits, base_bits, "blk.{blk_idx}: external sidecar == unaccelerated 0-ULP");
        }
    }

    // 2. REAP-pruned trunk (4 experts) + external sidecar (6 experts) -> 0-ULP GPU == CPU.
    let reap_trunk_spec = TinyNcSpec { n_exp: 4, top_k: 2, include_mtp: false, mtp_n_exp: Some(6), ..TinyNcSpec::default() };
    let reap_trunk_bytes = build_tiny_nemochonk_gguf(&reap_trunk_spec, &[], |_, _| {}, &[]);
    let reap_trunk_path = crate::tmp_path::TmpPath::new("nc-reap-trunk", "trunk.gguf");
    std::fs::write(&reap_trunk_path, &reap_trunk_bytes).unwrap();
    let reap_sc_bytes = crate::build_tiny_nemochonk_mtp_sidecar_gguf(
        &reap_trunk_spec, 0, &[("nemochonk.mtp.expert_count", Value::U32(6))], &[],
    );
    let reap_sc_path = crate::tmp_path::TmpPath::new("nc-reap-sidecar", "sidecar.gguf");
    std::fs::write(&reap_sc_path, &reap_sc_bytes).unwrap();
    precheck_mtp_model(&reap_trunk_path, &reap_sc_path, false).unwrap();
    let mut r_cpu = Gguf::open(&reap_trunk_path, Device::Cpu).unwrap().load_model_with(GgufLoadOptions::default()).unwrap();
    let mut r_gpu = Gguf::open(&reap_trunk_path, Device::Gpu).unwrap().load_model_with(GgufLoadOptions::default()).unwrap();
    attach_mtp_sidecar(&mut r_cpu, &reap_sc_path).unwrap();
    attach_mtp_sidecar(&mut r_gpu, &reap_sc_path).unwrap();
    let MtpHeadRef::NemoChonk(rh_cpu) = r_cpu.mtp_head().unwrap() else { panic!("expected NemoChonk MTP") };
    let MtpHeadRef::NemoChonk(rh_gpu) = r_gpu.mtp_head().unwrap() else { panic!("expected NemoChonk MTP") };
    assert_eq!(r_cpu.moe_geometry(), (4, 2));
    assert_eq!(rh_cpu.moe.up.num_experts(), 6);
    let (mut cc, mut cg) = (r_cpu.new_cache(), r_gpu.new_cache());
    cc.set_mtp_capture(true);
    cg.set_mtp_capture(true);
    let _ = r_cpu.forward(&[1, 4, 9], &mut cc, true).unwrap();
    let _ = r_gpu.forward(&[1, 4, 9], &mut cg, true).unwrap();
    let (hc, hg) = (cc.take_mtp_hidden().unwrap(), cg.take_mtp_hidden().unwrap());
    let (_, lc) = rh_cpu.forward_step(&r_cpu, &hc, &[4, 9, 2], Some(&mut rh_cpu.new_state(KvCacheConfig::default())), true).unwrap();
    let (_, lg) = rh_gpu.forward_step(&r_gpu, &hg, &[4, 9, 2], Some(&mut rh_gpu.new_state(KvCacheConfig::default())), true).unwrap();
    assert_eq!(lg.unwrap().to_bits().unwrap(), lc.unwrap().to_bits().unwrap(), "REAP external sidecar GPU == CPU 0-ULP");

    // 3. Dual MTP refusal (precheck + attach) & mismatched metadata/shape refusals (Error::Format).
    let ok_sc_path = crate::tmp_path::TmpPath::new("nc-ok-sc", "sidecar.gguf");
    std::fs::write(&ok_sc_path, crate::build_tiny_nemochonk_mtp_sidecar_gguf(&spec_trunk, 0, &[], &[])).unwrap();
    let dual_err = inner_msg(precheck_mtp_model(&inline_path, &ok_sc_path, false).unwrap_err());
    assert_eq!(dual_err, "nemochonk: inline blk.5 MTP and --mtp-model sidecar are mutually exclusive");
    let mut m_inl_cpu = load_gguf(&inline_bytes, Device::Cpu, GgufLoadOptions::default()).unwrap();
    assert_eq!(
        inner_msg(attach_mtp_sidecar(&mut m_inl_cpu, &ok_sc_path).unwrap_err()),
        "nemochonk: inline blk.5 MTP and --mtp-model sidecar are mutually exclusive"
    );

    let mut m_trunk_cpu = Gguf::open(&trunk_path, Device::Cpu).unwrap().load_model_with(GgufLoadOptions::default()).unwrap();
    for (tag, md, want) in [
        ("arch", ("general.architecture", Value::String("qwen4".into())), "nemochonk: MTP sidecar mismatch (arch: trunk=nemochonk, sidecar=qwen4)"),
        ("d_model", ("nemochonk.embedding_length", Value::U32(64)), "nemochonk: MTP sidecar mismatch (d_model: trunk=32, sidecar=64)"),
        ("vocab", ("nemochonk.vocab_size", Value::U32(128)), "nemochonk: MTP sidecar mismatch (vocab_size: trunk=64, sidecar=128)"),
        ("dsa_h", ("nemochonk.attention.indexer.head_count", Value::U32(8)), "nemochonk: MTP sidecar mismatch (dsa_num_heads: trunk=4, sidecar=8)"),
        ("dsa_d", ("nemochonk.attention.indexer.key_length", Value::U32(16)), "nemochonk: MTP sidecar mismatch (dsa_head_dim: trunk=8, sidecar=16)"),
        ("dsa_k", ("nemochonk.attention.indexer.top_k", Value::U32(8)), "nemochonk: MTP sidecar mismatch (dsa_top_k: trunk=4, sidecar=8)"),
        ("hkv", ("nemochonk.attention.head_count_kv", Value::U32(2)), "nemochonk: MTP sidecar mismatch (num_kv_heads: trunk=1, sidecar=2)"),
        ("hd", ("nemochonk.attention.key_length", Value::U32(32)), "nemochonk: MTP sidecar mismatch (head_dim: trunk=16, sidecar=32)"),
    ] {
        let bad_bytes = crate::build_tiny_nemochonk_mtp_sidecar_gguf(&spec_trunk, 0, &[md], &[]);
        let bad_path = crate::tmp_path::TmpPath::new(&format!("nc-bad-{tag}"), "sidecar.gguf");
        std::fs::write(&bad_path, &bad_bytes).unwrap();
        let e_pre = precheck_mtp_model(&trunk_path, &bad_path, false).unwrap_err();
        assert!(matches!(e_pre, rustymetal::Error::Format(_)), "{tag}: expected Error::Format, got {e_pre:?}");
        assert_eq!(inner_msg(e_pre), want, "{tag} precheck");
        let e_att = attach_mtp_sidecar(&mut m_trunk_cpu, &bad_path).unwrap_err();
        assert!(matches!(e_att, rustymetal::Error::Format(_)), "{tag}: expected Error::Format, got {e_att:?}");
        assert_eq!(inner_msg(e_att), want, "{tag} attach");
    }
}
