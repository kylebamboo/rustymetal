use super::*;

#[test]
fn synthetic_inkling2_loop_gpu_eq_cpu_and_cache_modes() {
    let tmp = TmpPath::dir("rustymetal_inkling2", "test");
    let gguf_q8 = tmp.join("synth_q8.gguf");
    write_synth_inkling_gguf(&gguf_q8, &SynthInklingOpts::default());

    let tokens = [3u32, 11, 27, 5, 19, 41, 8];

    let g_gpu = Gguf::open(&gguf_q8, Device::Gpu).unwrap();
    let g_cpu = Gguf::open(&gguf_q8, Device::Cpu).unwrap();
    let m_gpu = g_gpu.load_model().unwrap();
    let m_cpu = g_cpu.load_model().unwrap();
    assert_eq!(m_gpu.config.num_layers, 6);
    assert_eq!(m_gpu.inkling2.as_ref().unwrap().config.cache_slots(), 10);

    // 1. Default BF16 KV cache & F32 KV cache: GPU == CPU bit-exact (0 ULP).
    for store_dtype in [None, Some(Dtype::F32), Some(Dtype::F16)] {
        let kv_cfg = KvCacheConfig { store_dtype, ..Default::default() };
        let mut c_gpu = m_gpu.new_cache_with(kv_cfg).unwrap();
        let mut c_cpu = m_cpu.new_cache_with(kv_cfg).unwrap();
        let y_gpu = m_gpu.forward(&tokens, &mut c_gpu, false).unwrap();
        let y_cpu = m_cpu.forward(&tokens, &mut c_cpu, false).unwrap();
        assert_eq!(y_gpu.shape(), &[tokens.len(), 50]);
        assert_eq!(
            bits(&y_gpu.to_vec().unwrap()),
            bits(&y_cpu.to_vec().unwrap()),
            "GPU != CPU for store_dtype={store_dtype:?}"
        );

        let est = m_gpu.kv_estimate(tokens.len(), tokens.len() + 4, &kv_cfg, KvUse::MultiTurn);
        assert!(
            est.bytes >= c_gpu.bytes(),
            "kv_estimate bytes ({}) < measured cache bytes ({})",
            est.bytes,
            c_gpu.bytes()
        );
    }

    // 2. Under F32 KV store: one-shot prefill == chunked prefill == token-by-token decode == cacheless hidden_states.
    let f32_kv = KvCacheConfig { store_dtype: Some(Dtype::F32), ..Default::default() };
    let mut c_full = m_gpu.new_cache_with(f32_kv).unwrap();
    let full_logits = m_gpu.forward(&tokens, &mut c_full, false).unwrap().to_vec().unwrap();

    let chunk_kv = KvCacheConfig { store_dtype: Some(Dtype::F32), prefill_chunk: Some(2), ..Default::default() };
    let mut c_chunk = m_gpu.new_cache_with(chunk_kv).unwrap();
    let chunk_logits = m_gpu.forward(&tokens, &mut c_chunk, false).unwrap().to_vec().unwrap();
    assert_eq!(bits(&full_logits), bits(&chunk_logits), "chunked prefill != one-shot prefill");

    let mut c_step = m_gpu.new_cache_with(f32_kv).unwrap();
    let mut step_logits = Vec::new();
    for &tok in &tokens {
        let row = m_gpu.forward(&[tok], &mut c_step, true).unwrap().to_vec().unwrap();
        step_logits.extend_from_slice(&row);
    }
    assert_eq!(bits(&full_logits), bits(&step_logits), "step-by-step decode != one-shot prefill");

    let h_cacheless = m_gpu.hidden_states(&tokens).unwrap();
    let cacheless_logits = m_gpu.logits_from_hidden(&h_cacheless).unwrap().to_vec().unwrap();
    assert_eq!(bits(&full_logits), bits(&cacheless_logits), "cacheless hidden_states != F32 cached forward");

    // 3. BF16 float GGUF + --f32-residual: GPU == CPU bit-exact (0 ULP).
    let gguf_bf16 = tmp.join("synth_bf16.gguf");
    write_synth_inkling_gguf(&gguf_bf16, &SynthInklingOpts { quant_q8: false, weight_bf16: true, ..Default::default() });
    for f32_res in [false, true] {
        let opts = GgufLoadOptions { f32_residual: f32_res, ..Default::default() };
        let mg = Gguf::open(&gguf_bf16, Device::Gpu).unwrap().load_model_with(opts).unwrap();
        let mc = Gguf::open(&gguf_bf16, Device::Cpu).unwrap().load_model_with(opts).unwrap();
        let mut cg = mg.new_cache();
        let mut cc = mc.new_cache();
        let yg = mg.forward(&tokens[..4], &mut cg, true).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();
        let yc = mc.forward(&tokens[..4], &mut cc, true).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();
        assert_eq!(bits(&yg), bits(&yc), "BF16 GGUF (f32_residual={f32_res}) GPU != CPU");
    }

    // 4. Non-looped `inkling2` architecture also runs GPU == CPU bit-exact.
    let gguf_noloop = tmp.join("synth_noloop.gguf");
    write_synth_inkling_gguf(&gguf_noloop, &SynthInklingOpts { arch: "inkling2", ..Default::default() });
    let mg_nl = Gguf::open(&gguf_noloop, Device::Gpu).unwrap().load_model().unwrap();
    let mc_nl = Gguf::open(&gguf_noloop, Device::Cpu).unwrap().load_model().unwrap();
    assert_eq!(mg_nl.inkling2.as_ref().unwrap().config.cache_slots(), 6);
    let mut cg_nl = mg_nl.new_cache();
    let mut cc_nl = mc_nl.new_cache();
    let yg_nl = mg_nl.forward(&tokens, &mut cg_nl, true).unwrap().to_vec().unwrap();
    let yc_nl = mc_nl.forward(&tokens, &mut cc_nl, true).unwrap().to_vec().unwrap();
    assert_eq!(bits(&yg_nl), bits(&yc_nl), "non-looped inkling2 GPU != CPU");
}

/// Inkling 2 `ExecMode::Fast` decode (`t = 1` and `t = 2..=4`) routes to `FastRelSinkAttention`
/// (taking the split-K `t1_attn_rel_sink_decode_d64` kernel) and matches `ExecMode::Exact`.
#[test]
fn inkling2_fast_decode_uses_rel_sink_decode_and_matches_exact() {
    let tmp = TmpPath::dir("rustymetal_inkling2", "fast_dec");
    let path = tmp.join("synth_d64.gguf");
    write_synth_inkling_gguf(
        &path,
        &SynthInklingOpts {
            dims_override: Some((64, 2, 1, 64)),
            ..Default::default()
        },
    );

    let me = Gguf::open(&path, Device::Gpu).unwrap().load_model().unwrap();
    let mut mf = Gguf::open(&path, Device::Gpu).unwrap().load_model().unwrap();
    mf.exec_mode = rustymetal::ExecMode::Fast;
    let slots = me.inkling2.as_ref().unwrap().config.cache_slots();

    let count_op = |a: &Array, name: &str| -> usize {
        rustymetal::graph_stats(&[a]).into_iter().find(|(n, _)| n == name).map_or(0, |(_, c)| c)
    };

    // Graph wiring check: Fast emits FastRelSinkAttention for t <= 4 and t >= 16, exact prim for t = 5..15.
    for (t, want_fast) in [(1usize, slots), (2, slots), (4, slots), (5, 0), (16, slots)] {
        let toks: Vec<u32> = (0..t as u32).map(|i| (i * 3 + 1) % 45).collect();
        let hf = mf.hidden_states(&toks).unwrap();
        assert_eq!(
            count_op(&hf, "FastRelSinkAttention"),
            want_fast,
            "Fast Inkling 2 t={t}: expected {want_fast} FastRelSinkAttention nodes"
        );
        let he = me.hidden_states(&toks).unwrap();
        assert_eq!(count_op(&he, "FastRelSinkAttention"), 0, "Exact must never emit FastRelSinkAttention");
    }

    // 1. Exact-prefilled KV/conv cache -> Fast vs Exact decode (`t = 1`, `t = 2..=4`): isolates the
    //    split-K `t1_attn_rel_sink_decode_d64` decode path from half8x8 prefill drift.
    let f32_kv = KvCacheConfig { store_dtype: Some(Dtype::F32), ..Default::default() };
    let prompt: Vec<u32> = (0..18u32).map(|i| (i * 5 + 2) % 45).collect();
    let mut ce = me.new_cache_with(f32_kv).unwrap();
    let mut cf = me.new_cache_with(f32_kv).unwrap();
    let _ = me.forward(&prompt, &mut ce, true).unwrap().to_vec().unwrap();
    let _ = me.forward(&prompt, &mut cf, true).unwrap().to_vec().unwrap();

    for step in [&[7u32][..], &[13], &[4, 21], &[9, 15, 29], &[2, 11, 24, 38]] {
        let le = me.forward(step, &mut ce, false).unwrap().to_vec().unwrap();
        let lf = mf.forward(step, &mut cf, false).unwrap().to_vec().unwrap();
        assert_eq!(le.len(), lf.len());
        let scale = le.iter().fold(1.0f32, |m, &v| m.max(v.abs()));
        let max_err = le
            .iter()
            .zip(&lf)
            .fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs() / scale));
        assert!(max_err < 1e-3, "Inkling 2 Fast decode (identical prefill) t={} max_rel_err={max_err}", step.len());
    }

    // 2. End-to-end Fast prefill (18 tokens -> T1 Flash prefill) + Fast decode (`t = 1..=4`) vs Exact.
    let mut ce2 = me.new_cache_with(f32_kv).unwrap();
    let mut cf2 = mf.new_cache_with(f32_kv).unwrap();
    let _ = me.forward(&prompt, &mut ce2, true).unwrap().to_vec().unwrap();
    let _ = mf.forward(&prompt, &mut cf2, true).unwrap().to_vec().unwrap();
    for step in [&[7u32][..], &[4, 21], &[2, 11, 24, 38]] {
        let le = me.forward(step, &mut ce2, false).unwrap().to_vec().unwrap();
        let lf = mf.forward(step, &mut cf2, false).unwrap().to_vec().unwrap();
        let scale = le.iter().fold(1.0f32, |m, &v| m.max(v.abs()));
        let max_err = le
            .iter()
            .zip(&lf)
            .fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs() / scale));
        assert!(max_err < 5e-2, "Inkling 2 Fast prefill+decode t={} max_rel_err={max_err}", step.len());
    }
}

#[test]
fn non_equivalent_mutations_change_logits() {
    let tmp = TmpPath::dir("rustymetal_inkling2", "mut");
    let tokens = [2u32, 14, 9, 31, 6];

    let run = |name: &str, opts: SynthInklingOpts| -> Vec<u32> {
        let p = tmp.join(name);
        write_synth_inkling_gguf(&p, &opts);
        let g = Gguf::open(&p, Device::Gpu).unwrap();
        let m = g.load_model().unwrap();
        let mut c = m.new_cache();
        bits(&m.forward(&tokens, &mut c, true).unwrap().to_vec().unwrap())
    };

    let base = run("base.gguf", SynthInklingOpts::default());
    assert_ne!(base, run("passes2.gguf", SynthInklingOpts { loop_passes: 2, ..Default::default() }), "loop.count 3->2 must change logits");
    assert_ne!(base, run("no_gain.gguf", SynthInklingOpts { zero_ctrl_gain: true, ..Default::default() }), "cross-pass loop_ctrl_gain must affect passes 2..3");
    assert_ne!(base, run("no_sink.gguf", SynthInklingOpts { sink_scale: 0.0, ..Default::default() }), "attn_sink_proj must affect attention denominator");
    assert_ne!(base, run("no_rel.gguf", SynthInklingOpts { rel_bias_scale: 0.0, ..Default::default() }), "attn_rel_bias must affect attention scores");
    assert_ne!(base, run("no_dync.gguf", SynthInklingOpts { dyn_conv_scale: 0.0, ..Default::default() }), "global dynamic conv taps must affect K/V");
    assert_ne!(base, run("cap2.gguf", SynthInklingOpts { final_softcap: 1.5, ..Default::default() }), "final_logit_softcapping must affect output logits");
}

#[test]
fn tokenizer_and_fail_closed_refusals() {
    // 1. `"inkling2"` GGUF pre-tokenizer: Pattern::Gpt4o + ignore_merges = true + no default BOS.
    let bc_a = "Hello";
    let h = Header {
        version: 3,
        alignment: 32,
        metadata: vec![
            ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
            ("tokenizer.ggml.pre".into(), Value::String("inkling2".into())),
            (
                "tokenizer.ggml.tokens".into(),
                Value::Array(ArrayValue::String(vec![
                    "H".into(),
                    "e".into(),
                    "l".into(),
                    "o".into(),
                    "ll".into(),
                    bc_a.into(),
                    "<|message_user|>".into(),
                    "<|end_message|>".into(),
                    "<|content_model_end_sampling|>".into(),
                ])),
            ),
            (
                "tokenizer.ggml.token_type".into(),
                Value::Array(ArrayValue::I32(vec![1, 1, 1, 1, 1, 1, 3, 3, 3])),
            ),
            ("tokenizer.ggml.merges".into(), Value::Array(ArrayValue::String(vec!["l l".into()]))),
            ("tokenizer.ggml.eos_token_id".into(), Value::U32(8)),
        ],
        tensors: vec![],
        data_start: 32,
    };
    assert_eq!(Tokenizer::gguf_bos(&h).unwrap(), None);
    let tok = Tokenizer::from_gguf_header(&h).unwrap();
    // `ignore_merges = true` matches whole-word `"Hello"` (id 5) directly without needing merges,
    // and partitions special control tokens cleanly.
    let ids = tok.encode("<|message_user|>Hello<|end_message|>", true).unwrap();
    assert_eq!(ids, vec![6, 5, 7]);
    assert_eq!(tok.decode(&[6, 5, 7, 8], true).unwrap(), "Hello");

    // 2. Fail-closed loader & unsupported subsystem refusals.
    let tmp = TmpPath::dir("rustymetal_inkling2", "refuse");

    // loop.varying = true -> Error::Unsupported
    let p_var = tmp.join("var.gguf");
    write_synth_inkling_gguf(&p_var, &SynthInklingOpts { varying: true, ..Default::default() });
    assert!(matches!(Gguf::open(&p_var, Device::Cpu).unwrap().load_model(), Err(Error::Unsupported(_))));

    // NVFP4 tensor -> Error::Unsupported naming NVFP4
    let p_nv = tmp.join("nvfp4.gguf");
    write_synth_inkling_gguf(
        &p_nv,
        &SynthInklingOpts {
            extra_tensor: Some(("blk.0.nvfp4_extra.weight", GgmlType::NVFP4, vec![64, 4])),
            ..Default::default()
        },
    );
    match Gguf::open(&p_nv, Device::Cpu).unwrap().load_model() {
        Err(Error::Unsupported(msg)) => assert!(msg.contains("NVFP4"), "expected NVFP4 in error, got {msg}"),
        other => panic!("expected Unsupported(NVFP4), got {:?}", other.err()),
    }

    // Unknown extra F32 tensor -> Error::Unsupported
    let p_unk = tmp.join("unk.gguf");
    write_synth_inkling_gguf(
        &p_unk,
        &SynthInklingOpts {
            extra_tensor: Some(("vision_tower.patch_embd.weight", GgmlType::F32, vec![32, 32])),
            ..Default::default()
        },
    );
    assert!(matches!(Gguf::open(&p_unk, Device::Cpu).unwrap().load_model(), Err(Error::Unsupported(_))));

    // vocab_size_unpadded != tokenizer.ggml.tokens.len() -> Error::Format
    let p_voc = tmp.join("voc.gguf");
    write_synth_inkling_gguf(&p_voc, &SynthInklingOpts { vocab_unpadded_override: Some(48), ..Default::default() });
    assert!(matches!(Gguf::open(&p_voc, Device::Cpu).unwrap().load_model(), Err(Error::Format(_))));

    // Unsupported downstream full_train / modules_to_save / external window+quant cache modes -> Error::Unsupported
    let p_ok = tmp.join("ok.gguf");
    write_synth_inkling_gguf(&p_ok, &SynthInklingOpts::default());
    let m = Gguf::open(&p_ok, Device::Cpu).unwrap().load_model().unwrap();
    assert!(matches!(m.new_cache_with(KvCacheConfig { window: Some(16), ..Default::default() }), Err(Error::Unsupported(_))));
    assert!(matches!(m.new_cache_with(KvCacheConfig { quant: Some(KvQuant::Q8), ..Default::default() }), Err(Error::Unsupported(_))));
    assert!(matches!(
        LoraAdapter::new(&m, LoraConfig { modules_to_save: vec!["input_layernorm".into()], ..LoraConfig::default() }),
        Err(Error::Unsupported(_))
    ));
    // Inkling 2 imatrix is now supported; token id >= vocab_size_unpadded fails closed with pinned string.
    let mut im_col = ImatrixCollector::new(&m, &CollectOptions { chunk_size: 2, ..CollectOptions::default() }).unwrap();
    match im_col.collect_chunk(&m, &[3, 50]) {
        Err(Error::InvalidArgument(msg)) => {
            assert_eq!(msg, "token id 50 >= unpadded vocabulary size 50");
        }
        other => panic!("expected InvalidArgument for out-of-range unpadded token id, got {other:?}"),
    }
    assert!(matches!(FullTrainer::new(&m, FullTrainConfig::default()), Err(Error::Unsupported(_))));

    // Single canonical unsupported-architecture error for any non-contracted GGUF architecture tag.
    for bad_arch in ["gemma3", "falcon", "rwkv7", "mamba"] {
        let p_bad = tmp.join(format!("arch_{bad_arch}.gguf"));
        write_synth_inkling_gguf(&p_bad, &SynthInklingOpts { arch: bad_arch, ..Default::default() });
        let g = Gguf::open(&p_bad, Device::Cpu).unwrap();
        for res in [g.check_arch().map(|_| ()), g.load_model().map(|_| ())] {
            match res {
                Err(Error::Unsupported(msg)) => {
                    assert!(
                        msg.starts_with("unsupported GGUF architecture") && msg.contains(bad_arch),
                        "unexpected message for {bad_arch}: {msg}"
                    );
                }
                other => panic!("expected canonical Unsupported for {bad_arch}, got {other:?}"),
            }
        }
    }
}

fn assert_imatrix_bit_eq(a: &Imatrix, b: &Imatrix) {
    assert_eq!(a.chunk_count, b.chunk_count);
    assert_eq!(a.chunk_size, b.chunk_size);
    assert_eq!(a.entries.len(), b.entries.len());
    for (k, ea) in &a.entries {
        let eb = b.entries.get(k).unwrap_or_else(|| panic!("missing entry {k}"));
        assert_eq!(ea.counts, eb.counts, "{k} count mismatch");
        assert_eq!(bits(&ea.in_sum2), bits(&eb.in_sum2), "{k} in_sum2 bit mismatch");
    }
}

#[test]
fn inkling2_loop_imatrix_gpu_eq_cpu_counts_and_process_output() {
    let tmp = TmpPath::dir("rustymetal_inkling2", "imatrix_loop");
    let path = tmp.join("synth_loop_q8.gguf");
    write_synth_inkling_gguf(&path, &SynthInklingOpts::default());

    let m_gpu = Gguf::open(&path, Device::Gpu).unwrap().load_model().unwrap();
    let m_cpu = Gguf::open(&path, Device::Cpu).unwrap().load_model().unwrap();
    let d = m_gpu.config.hidden_size;
    let rank = m_gpu.inkling2.as_ref().unwrap().config.loop_cfg.as_ref().unwrap().gate_rank;
    let n_exp = m_gpu.config.moe.as_ref().unwrap().num_experts;
    let top_k = m_gpu.config.moe.as_ref().unwrap().num_experts_per_tok;

    // 2 chunks x 4 tokens (+ 1 trailing dropped token); 6 layers (0..2 prelude, 2..4 core x 3 passes, 4..6 coda)
    let tokens = [3u32, 11, 27, 5, 19, 41, 8, 14, 2];
    let (c_chunks, t_chunk, passes) = (2i64, 4i64, 3i64);
    let opts = CollectOptions {
        chunk_size: t_chunk as usize,
        max_chunks: None,
        process_output: true,
        datasets: vec!["calib.txt".into()],
    };

    let im_gpu = collect_imatrix(&m_gpu, &tokens, &opts, |_, _| {}).unwrap();
    let im_cpu = collect_imatrix(&m_cpu, &tokens, &opts, |_, _| {}).unwrap();
    assert_imatrix_bit_eq(&im_gpu, &im_cpu);
    assert_eq!(im_gpu.to_gguf_bytes().unwrap(), im_cpu.to_gguf_bytes().unwrap(), "serialized GGUF bytes must match GPU == CPU");

    // 6*9 + 3*2 global conv_proj + 2*12 controllers + 1 output.weight = 85 entries.
    assert_eq!(im_gpu.entries.len(), 85);
    assert_eq!(im_gpu.chunk_count, c_chunks as i32);
    assert_eq!(im_gpu.chunk_size, t_chunk as u32);

    let is_swa = &m_gpu.inkling2.as_ref().unwrap().config.is_swa;
    for (ip, &swa) in is_swa.iter().enumerate() {
        let mult = if (2..4).contains(&ip) { passes } else { 1 };
        let want_dense = mult * c_chunks * t_chunk;
        for suf in ["attn_q", "attn_k", "attn_v", "attn_gate", "attn_rel", "attn_sink_proj", "attn_output"] {
            let key = format!("blk.{ip}.{suf}.weight");
            let e = &im_gpu.entries[&key];
            assert_eq!(e.counts, vec![want_dense], "{key} count");
            assert!(e.in_sum2.iter().all(|v| v.is_finite() && *v >= 0.0), "{key} finite");
        }
        if !swa {
            for suf in ["attn_k_conv_proj", "attn_v_conv_proj"] {
                let key = format!("blk.{ip}.{suf}.weight");
                assert_eq!(im_gpu.entries[&key].counts, vec![want_dense], "{key} count");
            }
        }
        // Fused MoE keys only (no router, no split gate/up keys).
        assert!(!im_gpu.entries.contains_key(&format!("blk.{ip}.ffn_gate_inp.weight")));
        assert!(!im_gpu.entries.contains_key(&format!("blk.{ip}.ffn_gate_exps.weight")));
        assert!(!im_gpu.entries.contains_key(&format!("blk.{ip}.ffn_up_exps.weight")));
        let want_moe = mult * c_chunks * t_chunk * top_k as i64;
        for suf in ["ffn_gate_up_exps", "ffn_down_exps"] {
            let key = format!("blk.{ip}.{suf}.weight");
            let e = &im_gpu.entries[&key];
            assert_eq!(e.counts.len(), n_exp, "{key} n_mat");
            assert_eq!(e.counts.iter().sum::<i64>(), want_moe, "{key} total routed count");
        }
        if (2..4).contains(&ip) {
            let want_ctrl = (passes - 1) * c_chunks * t_chunk;
            for nm in ["q", "k", "v", "ffn"] {
                let kd = format!("blk.{ip}.loop_{nm}_ctrl_down.weight");
                assert_eq!(im_gpu.entries[&kd].counts, vec![want_ctrl], "{kd} count");
                assert_eq!(im_gpu.entries[&kd].in_sum2.len(), 2 * d, "{kd} cols");
                for part in ["gain", "forget"] {
                    let kp = format!("blk.{ip}.loop_{nm}_ctrl_{part}.weight");
                    assert_eq!(im_gpu.entries[&kp].counts, vec![want_ctrl], "{kp} count");
                    assert_eq!(im_gpu.entries[&kp].in_sum2.len(), rank, "{kp} cols");
                }
            }
        }
    }

    // --process-output with vocab_size_unpadded (50) < vocab_size (64): ne0 = D, bit-exact vs hidden_states -> output_norm.
    let out_e = &im_gpu.entries["output.weight"];
    assert_eq!(out_e.counts, vec![c_chunks * t_chunk]);
    assert_eq!(out_e.in_sum2.len(), d);
    let mut ref_out_s2 = vec![0.0f32; d];
    for ch in tokens.chunks_exact(t_chunk as usize) {
        let h = m_cpu.hidden_states(ch).unwrap();
        let hn = m_cpu.norm.forward(&h).unwrap().try_astype(Dtype::F32).unwrap();
        let s2 = hn.try_binary(&hn, rustymetal::BinaryOp::Mul).unwrap().try_sum(0).unwrap().to_vec().unwrap();
        for (dst, v) in ref_out_s2.iter_mut().zip(s2) {
            *dst = reference::ops::add(*dst, v);
        }
    }
    assert_eq!(bits(&out_e.in_sum2), bits(&ref_out_s2), "output.weight s2 must match hidden_states -> output_norm 0-ULP");

    // Legacy .dat refuses multi-matrix MoE entries with pinned string.
    match im_gpu.to_legacy_bytes() {
        Err(Error::Unsupported(msg)) => {
            assert_eq!(
                msg,
                "imatrix entry \"blk.0.ffn_down_exps.weight\": legacy .dat format supports single-matrix entries only (got 4 matrices; write .gguf instead)"
            );
        }
        other => panic!("expected Unsupported on legacy .dat with MoE entries, got {other:?}"),
    }

    // IA³ adapter (incl. feedforward scale_input on O and scale_input_gathered on MoE Down)
    // attached on Inkling 2 loop collects 0-ULP GPU == CPU and shifts stats after 1 step.
    {
        use rustymetal::lora::{Ia3Config, LoraTrainer, completion_mask};
        let mut m_ad_g = Gguf::open(&path, Device::Gpu).unwrap().load_model().unwrap();
        let mut m_ad_c = Gguf::open(&path, Device::Cpu).unwrap().load_model().unwrap();
        let icfg = Ia3Config::for_model(&m_ad_g.config);
        LoraAdapter::new_ia3(&m_ad_g, icfg.clone()).unwrap().install_into(&mut m_ad_g).unwrap();
        LoraAdapter::new_ia3(&m_ad_c, icfg).unwrap().install_into(&mut m_ad_c).unwrap();
        let mask = completion_mask(2, tokens.len());
        LoraTrainer::new(&m_ad_g, 5e-2, 0.0).unwrap().step(&mut m_ad_g, &tokens, &mask).unwrap();
        LoraTrainer::new(&m_ad_c, 5e-2, 0.0).unwrap().step(&mut m_ad_c, &tokens, &mask).unwrap();
        let im_ad_g = collect_imatrix(&m_ad_g, &tokens, &opts, |_, _| {}).unwrap();
        let im_ad_c = collect_imatrix(&m_ad_c, &tokens, &opts, |_, _| {}).unwrap();
        assert_imatrix_bit_eq(&im_ad_g, &im_ad_c);
        assert_ne!(
            bits(&im_ad_g.entries["blk.0.ffn_down_exps.weight"].in_sum2),
            bits(&im_gpu.entries["blk.0.ffn_down_exps.weight"].in_sum2),
            "trained IA3 adapter must affect Inkling 2 imatrix activations"
        );
    }

    // Non-looped `inkling2` also collects GPU == CPU 0-ULP with C*T everywhere and no loop_* keys.
    let p_nl = tmp.join("synth_noloop.gguf");
    write_synth_inkling_gguf(&p_nl, &SynthInklingOpts { arch: "inkling2", ..Default::default() });
    let nl_gpu = Gguf::open(&p_nl, Device::Gpu).unwrap().load_model().unwrap();
    let nl_cpu = Gguf::open(&p_nl, Device::Cpu).unwrap().load_model().unwrap();
    let im_nl_g = collect_imatrix(&nl_gpu, &tokens, &opts, |_, _| {}).unwrap();
    let im_nl_c = collect_imatrix(&nl_cpu, &tokens, &opts, |_, _| {}).unwrap();
    assert_imatrix_bit_eq(&im_nl_g, &im_nl_c);
    assert!(im_nl_g.entries.keys().all(|k| !k.contains("loop_")));
    assert_eq!(im_nl_g.entries["blk.2.attn_q.weight"].counts, vec![c_chunks * t_chunk]);
}

#[test]
fn inkling2_swa_core_pass_gt0_emits_three_distinct_qkv_stats() {
    let tmp = TmpPath::dir("rustymetal_inkling2", "swa_qkv_diverge");
    let path = tmp.join("synth_loop.gguf");
    write_synth_inkling_gguf(&path, &SynthInklingOpts::default());
    let m = Gguf::open(&path, Device::Cpu).unwrap().load_model().unwrap();
    let tokens = [3u32, 11, 27, 5];
    let opts = CollectOptions { chunk_size: 4, max_chunks: Some(1), process_output: false, datasets: vec![] };
    let im = collect_imatrix(&m, &tokens, &opts, |_, _| {}).unwrap();

    // Prelude (blk.0) and coda (blk.4) are SWA with messages.is_none(): single shared col_sum2 across Q/K/V/gate/rel/sink_proj.
    for ip in [0usize, 4] {
        let q = bits(&im.entries[&format!("blk.{ip}.attn_q.weight")].in_sum2);
        for suf in ["attn_k", "attn_v", "attn_gate", "attn_rel", "attn_sink_proj"] {
            assert_eq!(
                q,
                bits(&im.entries[&format!("blk.{ip}.{suf}.weight")].in_sum2),
                "non-core SWA blk.{ip}.{suf} must share inputs[0] with attn_q"
            );
        }
    }

    // Core SWA layer blk.2 executes pass 0 (shared) + passes 1..2 (messages.is_some(), ctrls[0..3] diverge Q/K/V).
    let q2 = bits(&im.entries["blk.2.attn_q.weight"].in_sum2);
    let k2 = bits(&im.entries["blk.2.attn_k.weight"].in_sum2);
    let v2 = bits(&im.entries["blk.2.attn_v.weight"].in_sum2);
    assert_ne!(q2, k2, "core SWA blk.2 pass>0 must emit distinct col_sum2 for attn_q vs attn_k");
    assert_ne!(q2, v2, "core SWA blk.2 pass>0 must emit distinct col_sum2 for attn_q vs attn_v");
    assert_ne!(k2, v2, "core SWA blk.2 pass>0 must emit distinct col_sum2 for attn_k vs attn_v");
    for suf in ["attn_gate", "attn_rel", "attn_sink_proj"] {
        assert_eq!(
            q2,
            bits(&im.entries[&format!("blk.2.{suf}.weight")].in_sum2),
            "core SWA blk.2.{suf} must share inputs[0] with attn_q"
        );
    }

    // Global layer blk.1: inputs[0] -> q/gate/rel/sink, inputs[1] -> k/k_conv_proj, inputs[2] -> v/v_conv_proj.
    let q1 = bits(&im.entries["blk.1.attn_q.weight"].in_sum2);
    let k1 = bits(&im.entries["blk.1.attn_k.weight"].in_sum2);
    let v1 = bits(&im.entries["blk.1.attn_v.weight"].in_sum2);
    assert_ne!(q1, k1);
    assert_ne!(q1, v1);
    assert_ne!(k1, v1);
    assert_eq!(k1, bits(&im.entries["blk.1.attn_k_conv_proj.weight"].in_sum2));
    assert_eq!(v1, bits(&im.entries["blk.1.attn_v_conv_proj.weight"].in_sum2));
}

#[test]
fn inkling2_imatrix_intra_chunk_overflow_is_atomic() {
    let tmp = TmpPath::dir("rustymetal_inkling2", "im_overflow");
    let p_ok = tmp.join("ok.gguf");
    let p_ovf = tmp.join("ovf.gguf");
    let p_nan = tmp.join("inf.gguf");

    // Use F32 weights so norm scale 6.0e18 and proj scale 1e-19 stay exact normal f32s:
    // each pass produces finite s2 < f32::MAX (even at peak rms_norm entry ~2.9: (2.9*6e18)^2 ~ 3.02e38),
    // while cumulative pass0 + pass1 + pass2 > f32::MAX.
    write_synth_inkling_gguf(&p_ok, &SynthInklingOpts { quant_q8: false, ..Default::default() });
    write_synth_inkling_gguf(
        &p_ovf,
        &SynthInklingOpts {
            quant_q8: false,
            attn_norm_override: Some((2, 6.0e18, 1e-19)),
            ..Default::default()
        },
    );
    write_synth_inkling_gguf(
        &p_nan,
        &SynthInklingOpts {
            quant_q8: false,
            attn_norm_override: Some((0, 1.0e20, 1e-20)),
            ..Default::default()
        },
    );

    let m_ok = Gguf::open(&p_ok, Device::Cpu).unwrap().load_model().unwrap();
    let m_ovf = Gguf::open(&p_ovf, Device::Cpu).unwrap().load_model().unwrap();
    let m_inf = Gguf::open(&p_nan, Device::Cpu).unwrap().load_model().unwrap();
    let opts = CollectOptions { chunk_size: 1, max_chunks: None, process_output: false, datasets: vec![] };

    // 1. Chunk 0 intra-chunk cumulative f32 overflow (pass0 + pass1 + pass2) fails closed atomically.
    let mut col0 = ImatrixCollector::new(&m_ovf, &opts).unwrap();
    match col0.collect_chunk(&m_ovf, &[3]) {
        Err(Error::Unsupported(msg)) => {
            assert_eq!(msg, "imatrix: accumulated sum2 overflowed f32 in \"blk.2.attn_q.weight\"");
        }
        other => panic!("expected cumulative overflow Unsupported on chunk 0, got {other:?}"),
    }
    assert_eq!(col0.chunk_count(), 0);
    assert!(matches!(col0.finish(), Err(Error::InvalidArgument(_))));

    // 2. Chunk 1 intra-chunk cumulative overflow after a valid chunk 0 leaves chunk 0 entries untouched.
    let baseline = collect_imatrix(&m_ok, &[5], &opts, |_, _| {}).unwrap();
    let mut col1 = ImatrixCollector::new(&m_ok, &opts).unwrap();
    col1.collect_chunk(&m_ok, &[5]).unwrap();
    assert_eq!(col1.chunk_count(), 1);
    match col1.collect_chunk(&m_ovf, &[3]) {
        Err(Error::Unsupported(msg)) => {
            assert_eq!(msg, "imatrix: accumulated sum2 overflowed f32 in \"blk.2.attn_q.weight\"");
        }
        other => panic!("expected cumulative overflow Unsupported on chunk 1, got {other:?}"),
    }
    assert_eq!(col1.chunk_count(), 1);
    let after_err = col1.finish().unwrap();
    assert_imatrix_bit_eq(&baseline, &after_err);

    // 3. Single-pass non-finite squared sum hits pinned string and leaves collector untouched.
    let mut col2 = ImatrixCollector::new(&m_inf, &opts).unwrap();
    match col2.collect_chunk(&m_inf, &[3]) {
        Err(Error::Unsupported(msg)) => {
            assert_eq!(msg, "imatrix: non-finite activation squared sum in \"blk.0.attn_q.weight\"");
        }
        other => panic!("expected non-finite Unsupported, got {other:?}"),
    }
    assert_eq!(col2.chunk_count(), 0);
}

#[test]
fn inkling2_imatrix_refuses_offloaded_experts() {
    let tmp = TmpPath::dir("rustymetal_inkling2", "im_offload");
    let path = tmp.join("synth_offload.gguf");
    write_synth_inkling_gguf(&path, &SynthInklingOpts::default());

    let off_opts = OffloadOptions { mode: OffloadMode::Moe, moe_cache_mib: 4, ..OffloadOptions::default() };
    let g = Gguf::open_with_offload(&path, Device::Gpu, &off_opts).unwrap();
    let m_off = g.load_model_with_offload(GgufLoadOptions::default(), &off_opts).unwrap();

    match ImatrixCollector::new(&m_off, &CollectOptions::default()) {
        Err(Error::Unsupported(msg)) => {
            assert_eq!(msg, "imatrix: offloaded Inkling 2 MoE experts are not supported");
        }
        other => panic!("expected Unsupported for offloaded Inkling 2 imatrix, got {:?}", other.err()),
    }
}

#[test]
fn inkling2_bf16_gguf_quantize_q4km_and_iq4xs_roundtrip() {
    let tmp = TmpPath::dir("rustymetal_inkling2", "quant_rt");
    let p_bf16 = tmp.join("synth_bf16.gguf");
    // d=256 (%256==0) so Q4_K/IQ4_XS actually encode 256-blocks; h=8, hkv=2 (n_gqa=4 >= 4);
    // hd=32 so attn_q_clip [32,8] has ne0%32==0; im=96 (%32==0, %256!=0) mirrors I_e=1152 fallback.
    write_synth_inkling_gguf(
        &p_bf16,
        &SynthInklingOpts {
            quant_q8: false,
            weight_bf16: true,
            dims_override: Some((256, 8, 2, 32)),
            im_override: Some(96),
            ..Default::default()
        },
    );

    // 1. Collect imatrix on the BF16 model (with --process-output).
    let m_bf16 = Gguf::open(&p_bf16, Device::Gpu).unwrap().load_model().unwrap();
    let calib = [3u32, 11, 27, 5, 19, 41, 8, 14];
    let im = collect_imatrix(
        &m_bf16,
        &calib,
        &CollectOptions { chunk_size: 4, max_chunks: Some(2), process_output: true, datasets: vec!["calib.txt".into()] },
        |_, _| {},
    )
    .unwrap();
    let im_rt = Imatrix::from_bytes(&im.to_gguf_bytes().unwrap()).unwrap();

    // 2. Plan checks: pure Q4_K does NOT promote attn_sink_proj; --tensor-type overrides promotion;
    //    unsupported K-mix arch message includes inkling2 and inkling2_loop.
    let g_bf16 = Gguf::open(&p_bf16, Device::Cpu).unwrap();
    let pure_plan = plan_overridden(&g_bf16, QuantType::Q4K, true, &PlanOverrides::default()).unwrap();
    let sink_idx = g_bf16.tensors().iter().position(|t| t.name == "blk.0.attn_sink_proj.weight").unwrap();
    assert_eq!(pure_plan[sink_idx], GgmlType::Q4_K, "pure Q4_K must not promote attn_sink_proj");

    let mut ov_sink = PlanOverrides::default();
    ov_sink.push_tensor_type("attn_sink_proj=q5_0").unwrap();
    let ov_plan = plan_overridden(&g_bf16, QuantType::Q4KM, true, &ov_sink).unwrap();
    assert_eq!(ov_plan[sink_idx], GgmlType::Q5_0, "--tensor-type must override attn_sink_proj Q8_0 promotion");

    // 3. Round-trip Q4_K_M and IQ4_XS with --imatrix and --tensor-type attn_output=q8_0.
    let mut ov = PlanOverrides::default();
    ov.push_tensor_type("attn_output=q8_0").unwrap();
    let tokens = [3u32, 11, 27, 5];

    let is_excluded_f32 = |name: &str| {
        name.ends_with("res_query.weight")
            || name.contains("loop_msg_query.weight")
            || name.contains("attn_q_clip.weight")
            || name.contains("attn_rel_clip.weight")
            || name.contains("attn_rel_bias.weight")
            || name.contains("attn_k_conv.weight")
            || name.contains("attn_v_conv.weight")
            || name.contains("attn_post_conv.weight")
            || name.contains("ffn_post_conv.weight")
            || name.contains("_norm.weight")
            || name.contains("ffn_gate_inp.weight")
            || name.ends_with("exp_probs_b.bias")
    };
    let is_loop_ctrl = |name: &str| {
        ["loop_q_ctrl_", "loop_k_ctrl_", "loop_v_ctrl_", "loop_ffn_ctrl_"]
            .iter()
            .any(|p| name.contains(p))
    };

    for (tag, qt) in [("q4km", QuantType::Q4KM), ("iq4xs", QuantType::IQ4XS)] {
        let out_t1 = tmp.join(format!("out_{tag}_t1.gguf"));
        let out_t4 = tmp.join(format!("out_{tag}_t4.gguf"));
        let make_opts = |threads| QuantizeOptions {
            threads,
            imatrix: Some(QuantImatrix { file_name: "im.gguf".into(), imatrix: im_rt.clone() }),
            overrides: ov.clone(),
            ..Default::default()
        };
        quantize_gguf(&p_bf16, &out_t1, qt, &make_opts(1)).unwrap();
        quantize_gguf(&p_bf16, &out_t4, qt, &make_opts(4)).unwrap();
        assert_eq!(
            std::fs::read(&out_t1).unwrap(),
            std::fs::read(&out_t4).unwrap(),
            "{tag}: quantize must be 0-ULP thread-invariant"
        );

        let g_out = Gguf::open(&out_t1, Device::Cpu).unwrap();
        for t in g_out.tensors() {
            if is_excluded_f32(&t.name) {
                assert_eq!(t.ty, GgmlType::F32, "{tag}: {} must remain F32", t.name);
            } else if is_loop_ctrl(&t.name) {
                assert_eq!(t.ty, GgmlType::BF16, "{tag}: {} must remain BF16", t.name);
            } else if t.name.contains("attn_sink_proj.weight")
                || t.name.contains("attn_k_conv_proj.weight")
                || t.name.contains("attn_v_conv_proj.weight")
            {
                assert_eq!(t.ty, GgmlType::Q8_0, "{tag}: {} must promote to Q8_0", t.name);
            } else if t.name.contains("attn_output.weight") {
                assert_eq!(t.ty, GgmlType::Q8_0, "{tag}: {} must honour --tensor-type attn_output=q8_0", t.name);
            } else if t.name.contains("ffn_gate_up_exps.weight") {
                let want = if qt == QuantType::Q4KM { GgmlType::Q4_K } else { GgmlType::IQ4_XS };
                assert_eq!(t.ty, want, "{tag}: {}", t.name);
            } else if t.name.contains("ffn_down_exps.weight") {
                if qt == QuantType::Q4KM {
                    assert!(matches!(t.ty, GgmlType::Q8_0 | GgmlType::Q5_0), "{tag}: {} got {:?}", t.name, t.ty);
                } else {
                    assert_eq!(t.ty, GgmlType::IQ4_NL, "{tag}: {} must fallback to IQ4_NL", t.name);
                }
            } else if qt == QuantType::IQ4XS && t.name.contains("attn_v.weight") {
                assert_eq!(t.ty, GgmlType::Q5_K, "{tag}: {} (n_gqa=4) must promote to Q5_K", t.name);
            }
        }

        // Reload via Gguf::load_model on GPU and CPU and verify finite 0-ULP GPU == CPU forward.
        let mg = Gguf::open(&out_t1, Device::Gpu).unwrap().load_model().unwrap();
        let mc = Gguf::open(&out_t1, Device::Cpu).unwrap().load_model().unwrap();
        let mut cg = mg.new_cache();
        let mut cc = mc.new_cache();
        let lg = mg.forward(&tokens, &mut cg, false).unwrap().to_vec().unwrap();
        let lc = mc.forward(&tokens, &mut cc, false).unwrap().to_vec().unwrap();
        assert_eq!(lg.len(), tokens.len() * 50);
        assert!(lg.iter().all(|v| v.is_finite()), "{tag}: logits must be finite");
        assert_eq!(bits(&lg), bits(&lc), "{tag}: reloaded quantized model GPU != CPU");
    }

    // 4. Non-looped `inkling2` also passes K-mix planning; already-quantized input and wrong-size imatrix fail closed with pinned strings.
    let p_nl = tmp.join("synth_noloop_bf16.gguf");
    write_synth_inkling_gguf(&p_nl, &SynthInklingOpts { arch: "inkling2", quant_q8: false, weight_bf16: true, ..Default::default() });
    let g_nl = Gguf::open(&p_nl, Device::Cpu).unwrap();
    assert!(plan_overridden(&g_nl, QuantType::Q4KM, false, &PlanOverrides::default()).is_ok());
    assert!(plan_overridden(&g_nl, QuantType::IQ4XS, true, &PlanOverrides::default()).is_ok());

    // Already-quantized GGUF refuses with pinned string.
    let p_q8 = tmp.join("out_q4km_t1.gguf");
    match quantize_gguf(&p_q8, &tmp.join("requant.gguf"), QuantType::Q4KM, &QuantizeOptions::default()) {
        Err(Error::Unsupported(msg)) => {
            assert!(
                msg.contains("dense F32/F16/BF16 input is required"),
                "unexpected requant refusal: {msg}"
            );
        }
        other => panic!("expected Unsupported on quantized input, got {other:?}"),
    }

    // Mismatched imatrix size refuses with pinned string.
    let mut bad_im = im_rt.clone();
    bad_im.entries.get_mut("blk.0.attn_q.weight").unwrap().in_sum2.truncate(16);
    let bad_opts = QuantizeOptions {
        imatrix: Some(QuantImatrix { file_name: "bad.gguf".into(), imatrix: bad_im }),
        ..Default::default()
    };
    match quantize_gguf(&p_bf16, &tmp.join("bad_im.gguf"), QuantType::Q4KM, &bad_opts) {
        Err(Error::InvalidArgument(msg)) => {
            assert_eq!(msg, "imatrix size 16 is different from tensor size 256 for blk.0.attn_q.weight");
        }
        other => panic!("expected InvalidArgument for mismatched imatrix size, got {other:?}"),
    }

    // Unknown architecture K-mix refusal lists inkling2 and inkling2_loop.
    let p_unk = tmp.join("unk_arch.gguf");
    write_synth_inkling_gguf(&p_unk, &SynthInklingOpts { arch: "falcon", quant_q8: false, weight_bf16: true, ..Default::default() });
    let g_unk = Gguf::open(&p_unk, Device::Cpu).unwrap();
    match plan_overridden(&g_unk, QuantType::Q4KM, false, &PlanOverrides::default()) {
        Err(Error::Unsupported(msg)) => {
            assert!(
                msg.starts_with("K-quant mixing rules are implemented for ")
                    && msg.contains("inkling2, inkling2_loop")
                    && msg.ends_with(", not \"falcon\""),
                "unexpected K-mix arch refusal: {msg}"
            );
        }
        other => panic!("expected Unsupported for falcon K-mix, got {other:?}"),
    }
}
