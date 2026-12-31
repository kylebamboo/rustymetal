use super::*;
use crate::deepseek2::{DeepSeek2Config, MlaQueryProj};
use crate::glm5::model::{Glm5Config, Glm5DsaBlock, Glm5DsaIndexer, Glm5Extra, Glm5IdxNorm, Glm5Layer, Glm5LayerKind, Glm5Mixer};
use crate::kvcache::persist::{StateReader, StateWriter};
use crate::mtp::MtpState;
use crate::nn::{Config, Embedding, FeedForward, Linear, Mlp, Projections, RmsNorm};
use crate::serve::slot_store::{decode_state, encode_state, model_fingerprint};
use crate::{Device, ExecMode};

pub(crate) fn det_arr(seed: u64, shape: &[usize], scale: f32, center: f32, dev: Device) -> Array {
    let n: usize = shape.iter().product();
    let mut s = seed;
    let vals: Vec<f32> = (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((s >> 40) as f32) / ((1u64 << 24) as f32);
            center + (2.0 * u - 1.0) * scale
        })
        .collect();
    Array::from_slice(&vals, shape, dev).unwrap()
}

pub(crate) fn tiny_glm54_model_with_kpool(dev: Device, share_for_mtp: bool, kpool: usize) -> LlamaModel {
    let (vocab, d, h, d_c, d_nope, d_r, d_v, q_rank, ff) = (32, 32, 2, 16, 8, 8, 8, 16, 48);
    let (idx_h, idx_d, idx_rd, idx_topk) = (2, 16, 8, 3);
    let lin = |seed, out, inp| Linear::Dense { w: det_arr(seed, &[out, inp], 0.2, 0.0, dev), bias: None };
    let norm = |seed, dim| RmsNorm { weight: det_arr(seed, &[dim], 0.1, 1.0, dev), eps: 1e-5, zc_raw: None };
    let mk_idx = |seed: u64| Glm5DsaIndexer {
        q_proj: lin(seed, idx_h * idx_d, q_rank),
        k_proj: lin(seed + 1, idx_d, d),
        k_norm: Some(Glm5IdxNorm::Layer {
            weight: det_arr(seed + 2, &[idx_d], 0.1, 1.0, dev),
            bias: det_arr(seed + 3, &[idx_d], 0.1, 0.05, dev),
            eps: 1e-6,
        }),
        head_weights: lin(seed + 4, idx_h, d),
        num_heads: idx_h,
        head_dim: idx_d,
        topk: idx_topk,
        kpool,
        always_select_tail: false,
        q_from_q_lora: true,
        weights_scale: 1.0 / 64.0, score_scale: 1.0, hadamard: false,
        rope_dim: idx_rd,
        rope_traditional: true,
        rope_at_tail: false,
    };
    let mk_dsa = |seed: u64, with_idx: bool, sg: Option<usize>| Glm5DsaBlock {
        q_proj: MlaQueryProj::LowRank {
            q_a: lin(seed, q_rank, d),
            q_a_norm: norm(seed + 1, q_rank),
            q_b: lin(seed + 2, h * (d_nope + d_r), q_rank),
        },
        kv_a: lin(seed + 3, d_c + d_r, d),
        kv_a_norm: norm(seed + 4, d_c),
        w_uk: det_arr(seed + 5, &[h, d_nope, d_c], 0.2, 0.0, dev),
        w_uv: det_arr(seed + 6, &[h, d_c, d_v], 0.2, 0.0, dev),
        o_proj: lin(seed + 7, d, h * d_v),
        indexer: with_idx.then(|| mk_idx(seed + 8)),
        share_group: sg,
    };
    let mk_ffn = |seed: u64| {
        FeedForward::Dense(Mlp {
            gate_up: Projections::new(vec![lin(seed, ff, d), lin(seed + 1, ff, d)]).unwrap(),
            down: lin(seed + 2, d, ff),
        })
    };
    let mla = DeepSeek2Config {
        q_lora_rank: Some(q_rank),
        kv_lora_rank: d_c,
        qk_nope_head_dim: d_nope,
        qk_rope_head_dim: d_r,
        v_head_dim: d_v,
        num_heads: h,
        attn_scale: 1.0f32 / ((d_nope + d_r) as f32).sqrt(),
        rope_traditional: true,
        mistral4: false,
        exact_moe_down: false,
    };
    let g5_cfg = Glm5Config {
        mla,
        layer_types: vec![Glm5LayerKind::Dsa],
        hc_mult: 1,
        mhc_sinkhorn_iters: 1,
        index_num_heads: idx_h,
        index_head_dim: idx_d,
        index_rope_dim: idx_rd,
        index_rope_traditional: true,
        index_rope_at_tail: false,
        index_k_norm_eps: 1e-6,
        index_weights_scale: 1.0 / 64.0, index_score_scale: 1.0, index_hadamard: false,
        index_topk: idx_topk,
        index_kpool: kpool,
        index_kpool_always_select_tail: false,
        index_share_for_mtp_iteration: share_for_mtp,
        index_share_groups: vec![Some(0)],
        kda_num_k_heads: 1,
        kda_num_v_heads: 1,
        kda_head_k_dim: 4,
        kda_head_v_dim: 4,
        kda_conv_kernel: 2, mla_nope: false, loop_cfg: None,
    };
    let layer0 = Glm5Layer {
        input_norm: norm(10, d),
        mixer: Glm5Mixer::Dsa(Box::new(mk_dsa(20, true, Some(0)))),
        attn_mhc: None,
        post_attn_norm: norm(40, d),
        mlp: mk_ffn(50),
        ffn_mhc: None,
    };
    // MTP block deliberately has `share_group = None` to exercise Section 1.4 (`unwrap_or(0)`).
    let mtp_blk = Glm5MtpBlock {
        enorm: norm(60, d),
        hnorm: Glm5MtpHnorm::Single(norm(61, d)),
        eh_proj: lin(62, d, 2 * d),
        input_norm: norm(63, d),
        dsa: mk_dsa(70, true, None),
        post_attn_norm: norm(90, d),
        mlp: mk_ffn(100),
        head_norm: None,
        head_proj: None,
    };
    let cfg = Config {
        vocab_size: vocab,
        hidden_size: d,
        num_layers: 1,
        num_heads: h,
        num_kv_heads: 1,
        head_dim: d_nope + d_r,
        intermediate_size: ff,
        rms_norm_eps: 1e-5,
        rope_theta: 10000.0,
        rope_scaling: crate::rope::Scaling::None,
        tie_word_embeddings: Some(false),
        quantization: None,
        moe: None,
        hybrid: None,
        language_model_prefix: false,
        layer_attn: None,
        attn_temp_scale: None,
        sliding_window: None,
    };
    LlamaModel {
        config: cfg,
        embed: Embedding::device(lin(1, vocab, d), false),
        layers: vec![],
        norm: norm(2, d),
        lm_head: Some(lin(3, vocab, d)),
        device: dev,
        adapter: None,
        attn_impl: crate::AttnImpl::Exact,
        matmul_impl: crate::MatmulImpl::Exact,
        exec_mode: ExecMode::Exact,
        install_in_progress: false,
        steer: None,
        decoder_prefix: "model.".into(),
        lm_head_prefix: "lm_head".into(),
        qwen4: None,
        llama4: None,
        inkling2: None,
        muse: None,
        gemma4: None,
        deepseek2: None,
        glm5: Some(Box::new(Glm5Extra {
            config: g5_cfg, layers: vec![layer0], loop_gates: Vec::new(),
            mtp: Some(Box::new(Glm5MtpHead { blocks: vec![mtp_blk] })),
        })),
        gpt_oss: None,
        nanbeige: None,
        nemotron_h: None,
        nemochonk: None,
        deepseek41: None,
        media: None,
        sampling_arch: None,
        source_dir: None,
        max_position_embeddings: None,
        pooling_type: None,
        w0_identity: None,
        wsp_mutated: false,
        wsp_patch_digest: None,
        wsp_edit_epoch: 0,
        f32_residual: false,
        checkpoint_every: 0,
        checkpoint_mask: None,
        sac_enabled: false,
        sac_family: None,
    }
}

#[test]
fn mtp_index_share_none_group_hits_cache_and_persist_roundtrip_0ulp() {
    for dev in [Device::Cpu, Device::Gpu] {
        let model = tiny_glm54_model_with_kpool(dev, true, 1);
        let g5 = model.glm5.as_ref().unwrap();
        let mtp = g5.mtp.as_ref().unwrap();
        let prompt = [1u32, 3, 5, 7, 9, 11, 13];

        // 1. Prefill + populate verified MTP positions (`populate_state_only` runs indexer).
        let mut ca = model.new_cache();
        ca.set_mtp_capture(true);
        let _ = model.forward(&prompt[..5], &mut ca, false).unwrap();
        let h_seq = ca.take_mtp_hidden().unwrap();
        let mut st = mtp.new_state(KvCacheConfig::default());
        mtp.populate_state_only(&model, &h_seq.try_slice(1, 0, 4).unwrap(), &prompt[1..5], &mut st)
            .unwrap();
        assert_eq!(st.len(), 4);
        assert!(st.idx_k[0].is_some() && st.idx_pool[0].is_none());

        // 2. Direct `forward_step` with `share_group = None` and `share_for_mtp = true`:
        //    iter 0 populates `(gid=0, iter=0)` and writes `st.idx_k[0]`;
        //    iter 1 hits `(gid=0, iter=0)` WITHOUT re-scoring (leaving `st.idx_k[0]` ptr unchanged),
        //    whereas `share_for_mtp = false` re-runs the indexer and updates `st.idx_k[0]`.
        let mut st_noshare = st.clone();
        let mut sc = DsaIndexShareCache::with_mtp_sharing(true);
        let mut sc_no = DsaIndexShareCache::with_mtp_sharing(false);
        let h4 = h_seq.try_slice(1, 4, 5).unwrap();
        let (h_d0, _) = mtp.blocks[0]
            .forward_step(&model, &g5.config, &h4, &[prompt[5]], Some((&mut st, 0)), Some((&mut sc, 0)), true)
            .unwrap();
        let (h_d0_no, _) = mtp.blocks[0]
            .forward_step(&model, &g5.config, &h4, &[prompt[5]], Some((&mut st_noshare, 0)), Some((&mut sc_no, 0)), true)
            .unwrap();
        assert!(sc.get_for_mtp(0, 0).is_some(), "iter 0 must insert into gid=0 even when share_group is None");
        let idx_k_after_iter0 = st.idx_k[0].as_ref().unwrap().ptr_id();
        let idx_k_no_after_iter0 = st_noshare.idx_k[0].as_ref().unwrap().ptr_id();
        let _ = mtp.blocks[0]
            .forward_step(&model, &g5.config, &h_d0, &[prompt[6]], Some((&mut st, 0)), Some((&mut sc, 1)), true)
            .unwrap();
        let _ = mtp.blocks[0]
            .forward_step(&model, &g5.config, &h_d0_no, &[prompt[6]], Some((&mut st_noshare, 0)), Some((&mut sc_no, 1)), true)
            .unwrap();
        assert_eq!(
            st.idx_k[0].as_ref().unwrap().ptr_id(),
            idx_k_after_iter0,
            "iter 1 with share_for_mtp=true must hit DsaIndexShareCache and skip re-running indexer"
        );
        assert_ne!(
            st_noshare.idx_k[0].as_ref().unwrap().ptr_id(),
            idx_k_no_after_iter0,
            "iter 1 with share_for_mtp=false must re-run indexer and advance st.idx_k"
        );

        // 3. Persist round-trip (`write_state` -> `read_state`) on BOTH `KvCache` and
        //    `Glm5MtpState` after `kpool == 1` append + rewind produces 0-ULP identical decode!
        st.truncate(4);
        let mut buf = Vec::new();
        {
            let mut sw = StateWriter::new(&mut buf);
            ca.write_state(&mut sw).unwrap();
            st.write_state(&mut sw).unwrap();
        }
        let mut ca_rt = model.new_cache();
        let mut sr = StateReader::new(buf.as_slice());
        ca_rt.read_state(&mut sr, dev).unwrap();
        let mut st_rt = Glm5MtpState::read_state(KvCacheConfig::default(), &mut sr, dev).unwrap();

        let want_kv = model.forward(&prompt[5..], &mut ca, false).unwrap().to_bits().unwrap();
        let got_kv = model.forward(&prompt[5..], &mut ca_rt, false).unwrap().to_bits().unwrap();
        assert_eq!(got_kv, want_kv, "{dev:?}: KvCache kpool==1 persist round-trip must match 0-ULP");

        let (_, want_m) = mtp.blocks[0]
            .forward_step(&model, &g5.config, &h4, &[prompt[5]], Some((&mut st, 0)), None, true)
            .unwrap();
        let (_, got_m) = mtp.blocks[0]
            .forward_step(&model, &g5.config, &h4, &[prompt[5]], Some((&mut st_rt, 0)), None, true)
            .unwrap();
        assert_eq!(
            got_m.unwrap().to_bits().unwrap(),
            want_m.unwrap().to_bits().unwrap(),
            "{dev:?}: Glm5MtpState kpool==1 persist round-trip must match 0-ULP"
        );
    }
}

#[test]
fn mtp_kpool1_repeated_proposal_rewinds_retain_capacity_and_match_0ulp() {
    // Must-fix #2: two consecutive proposal-and-rewind cycles must retain the 3-D `[B, cap, D]`
    // physical capacity (never shrinking to `[B, target, D]`) and match a clean freshly-populated
    // state 0-ULP on both indexed keys and logits across GPU and CPU.
    let mut dev_cycle2_logits = Vec::new();
    let mut dev_cycle2_keys = Vec::new();

    for dev in [Device::Cpu, Device::Gpu] {
        let model = tiny_glm54_model_with_kpool(dev, false, 1);
        let g5 = model.glm5.as_ref().unwrap();
        let mtp = g5.mtp.as_ref().unwrap();
        let prompt: Vec<u32> = (0..8).map(|i| (i * 3 + 1) % 32).collect();

        // Prefill prompt[..5], populate verified MTP positions 0..4.
        let mut ca = model.new_cache();
        ca.set_mtp_capture(true);
        let _ = model.forward(&prompt[..5], &mut ca, false).unwrap();
        let h_pre = ca.take_mtp_hidden().unwrap();

        let mut st = mtp.new_state(KvCacheConfig::default());
        mtp.populate_state_only(&model, &h_pre.try_slice(1, 0, 4).unwrap(), &prompt[1..5], &mut st)
            .unwrap();
        assert_eq!(st.len(), 4);
        assert_eq!(st.idx_k[0].as_ref().unwrap().shape(), &[1, 64, 16]);
        assert!(st.idx_pool[0].is_none());

        // Cycle 1: propose 3 drafts (populates verified pos 4, runs draft steps 5..7, rewinds to 5).
        let h4 = h_pre.try_slice(1, 4, 5).unwrap();
        let d1 = mtp
            .propose_draft_with_sampling(&model, &h4, prompt[5], &mut st, &[], 3, None, None, 0.0)
            .unwrap();
        assert_eq!(d1.len(), 3);
        assert_eq!(st.len(), 5, "{dev:?}: cycle 1 must rewind logical len back to 5");
        assert_eq!(
            st.idx_k[0].as_ref().unwrap().shape(),
            &[1, 64, 16],
            "{dev:?}: cycle 1 rewind must retain [1, 64, 16] capacity"
        );
        assert!(st.idx_pool[0].is_none());

        // Advance main model by 1 verified token (`prompt[5]`), then run Cycle 2 proposal + rewind.
        ca.set_mtp_capture(true);
        let _ = model.forward(&[prompt[5]], &mut ca, false).unwrap();
        let h5 = ca.take_mtp_hidden().unwrap();
        let d2 = mtp
            .propose_draft_with_sampling(&model, &h5, prompt[6], &mut st, &[], 3, None, None, 0.0)
            .unwrap();
        assert_eq!(d2.len(), 3);
        assert_eq!(st.len(), 6, "{dev:?}: cycle 2 must rewind logical len back to 6");
        assert_eq!(
            st.idx_k[0].as_ref().unwrap().shape(),
            &[1, 64, 16],
            "{dev:?}: cycle 2 rewind must retain [1, 64, 16] capacity without shrink"
        );
        assert!(st.idx_pool[0].is_none());

        // Compare against a clean reference state populated directly with verified positions 0..6
        // (no draft steps or rewinds ever executed).
        let mut st_ref = mtp.new_state(KvCacheConfig::default());
        let h_0_6 = Array::try_concatenate(&[&h_pre, &h5], 1).unwrap();
        mtp.populate_state_only(&model, &h_0_6, &prompt[1..7], &mut st_ref).unwrap();
        assert_eq!(st_ref.len(), 6);

        let keys_rewound = st.idx_k[0].as_ref().unwrap().try_slice(1, 0, 6).unwrap().to_bits().unwrap();
        let keys_clean = st_ref.idx_k[0].as_ref().unwrap().try_slice(1, 0, 6).unwrap().to_bits().unwrap();
        assert_eq!(keys_rewound, keys_clean, "{dev:?}: active 0..6 idx_k bits must match clean state 0-ULP");

        // Run a next verified step on both states -> 0-ULP identical logits & active keys!
        ca.set_mtp_capture(true);
        let _ = model.forward(&[prompt[6]], &mut ca, false).unwrap();
        let h6 = ca.take_mtp_hidden().unwrap();
        let (_, logits_rewound) = mtp.blocks[0]
            .forward_step(&model, &g5.config, &h6, &[prompt[7]], Some((&mut st, 0)), None, true)
            .unwrap();
        let (_, logits_clean) = mtp.blocks[0]
            .forward_step(&model, &g5.config, &h6, &[prompt[7]], Some((&mut st_ref, 0)), None, true)
            .unwrap();
        let l_rew = logits_rewound.unwrap().to_bits().unwrap();
        let l_cln = logits_clean.unwrap().to_bits().unwrap();
        assert_eq!(l_rew, l_cln, "{dev:?}: post-rewind logits must match clean state 0-ULP");
        assert_eq!(st.idx_k[0].as_ref().unwrap().shape(), &[1, 64, 16]);

        dev_cycle2_logits.push(l_rew);
        dev_cycle2_keys.push(keys_rewound);

        // Also verify capacity doubling (64 -> 128) across a draft + rewind retains 128!
        let long_prompt: Vec<u32> = (0..66).map(|i| (i * 5 + 1) % 32).collect();
        let mut ca_long = model.new_cache();
        ca_long.set_mtp_capture(true);
        let _ = model.forward(&long_prompt[..64], &mut ca_long, false).unwrap();
        let h_long = ca_long.take_mtp_hidden().unwrap();
        let mut st_long = mtp.new_state(KvCacheConfig::default());
        mtp.populate_state_only(&model, &h_long.try_slice(1, 0, 63).unwrap(), &long_prompt[1..64], &mut st_long)
            .unwrap();
        assert_eq!(st_long.idx_k[0].as_ref().unwrap().shape(), &[1, 64, 16]);
        let h63 = h_long.try_slice(1, 63, 64).unwrap();
        let _ = mtp
            .propose_draft_with_sampling(&model, &h63, long_prompt[64], &mut st_long, &[], 3, None, None, 0.0)
            .unwrap();
        assert_eq!(st_long.len(), 64);
        assert_eq!(
            st_long.idx_k[0].as_ref().unwrap().shape(),
            &[1, 128, 16],
            "{dev:?}: draft crossing 64 -> 128 must retain cap=128 after rewind to 64"
        );
    }

    assert_eq!(dev_cycle2_keys[0], dev_cycle2_keys[1], "CPU vs GPU rewound idx_k 0-ULP");
    assert_eq!(dev_cycle2_logits[0], dev_cycle2_logits[1], "CPU vs GPU post-rewind logits 0-ULP");
}

#[test]
fn kpool1_fingerprint_versioned_legacy_refused_and_kpool4_unchanged() {
    // Must-fix #3:
    // 1. `kpool == 1` versions `model_fingerprint` with `;glm5_idx_k=rot_v1`.
    // 2. Ordinary `kpool > 1` (`kpool = 4`, GLM-5.3) preserves the legacy fingerprint verbatim.
    // 3. Loading a pre-change legacy slot/disk cache (missing `;glm5_idx_k=rot_v1`) fails closed.
    // 4. Hydrating or executing a `kpool == 1` cache carrying legacy `idx_pool = Some(...)` fails closed.
    let kv_cfg = KvCacheConfig::default();
    for dev in [Device::Cpu, Device::Gpu] {
        let m_k1 = tiny_glm54_model_with_kpool(dev, true, 1);
        let m_k4 = tiny_glm54_model_with_kpool(dev, true, 4);

        let fp_k1 = model_fingerprint(&m_k1, &kv_cfg, "glm5-test").unwrap();
        let fp_k4 = model_fingerprint(&m_k4, &kv_cfg, "glm5-test").unwrap();
        assert!(
            fp_k1.contains(";glm5_idx_k=rot_v1"),
            "kpool=1 fingerprint must include ;glm5_idx_k=rot_v1, got {fp_k1}"
        );
        assert!(
            !fp_k4.contains("glm5_idx_k"),
            "kpool=4 (GLM-5.3) must preserve legacy fingerprint without glm5_idx_k, got {fp_k4}"
        );
        assert_eq!(
            fp_k1.replace(";glm5_idx_k=rot_v1", ""),
            fp_k4,
            "kpool=1 and kpool=4 fingerprints must differ ONLY by ;glm5_idx_k=rot_v1"
        );

        let prompt = [1u32, 3, 5, 7, 9];
        let mut ca = m_k1.new_cache_with(kv_cfg).unwrap();
        ca.set_mtp_capture(true);
        let _ = m_k1.forward(&prompt, &mut ca, false).unwrap();
        let h_seq = ca.take_mtp_hidden().unwrap();
        let mtp = m_k1.glm5.as_ref().unwrap().mtp.as_ref().unwrap();
        let mut st = mtp.new_state(kv_cfg);
        mtp.populate_state_only(&m_k1, &h_seq.try_slice(1, 0, 4).unwrap(), &prompt[1..], &mut st)
            .unwrap();
        let h_last = h_seq.try_slice(1, 4, 5).unwrap();
        let ms = MtpState::Glm5(st.clone());

        // Legacy fingerprint (as written by pre-change build) must fail closed in `decode_state`.
        let mut legacy_bytes = Vec::new();
        encode_state(&mut legacy_bytes, "slot", &fp_k4, &prompt, &ca, Some((&ms, Some(&h_last)))).unwrap();
        let err = decode_state(legacy_bytes.as_slice(), &fp_k1, &m_k1, kv_cfg, Some(kv_cfg))
            .err()
            .expect("legacy unversioned kpool=1 state file must be refused");
        assert!(matches!(err, Error::InvalidArgument(_)), "expected InvalidArgument, got {err:?}");
        assert!(
            err.to_string().contains("glm5_idx_k"),
            "refusal should name glm5_idx_k mismatch, got: {err}"
        );

        // Current versioned state round-trips 0-ULP cleanly.
        let mut cur_bytes = Vec::new();
        encode_state(&mut cur_bytes, "slot", &fp_k1, &prompt, &ca, Some((&ms, Some(&h_last)))).unwrap();
        let (restored, _) = decode_state(cur_bytes.as_slice(), &fp_k1, &m_k1, kv_cfg, Some(kv_cfg)).unwrap();
        let mut ca_rt = restored.cache;
        let want_next = m_k1.forward(&[11], &mut ca, false).unwrap().to_bits().unwrap();
        let got_next = m_k1.forward(&[11], &mut ca_rt, false).unwrap().to_bits().unwrap();
        assert_eq!(got_next, want_next, "{dev:?}: versioned kpool=1 slot round-trip must match 0-ULP");

        // Spoofed/direct legacy payload containing `idx_pool = Some(...)` must fail closed in
        // BOTH `decode_state` AND direct `forward` / `forward_batch_tokens` / `MTP::forward_step`.
        let fake_pool = det_arr(999, &[1, 1, prompt.len(), 16], 0.1, 0.0, dev);
        let mut ca_legacy_pool = decode_state(cur_bytes.as_slice(), &fp_k1, &m_k1, kv_cfg, None)
            .unwrap()
            .0
            .cache;
        ca_legacy_pool.qwen4_idx_pool[0] = Some(fake_pool.clone());
        let mut bad_kv_bytes = Vec::new();
        encode_state(&mut bad_kv_bytes, "slot", &fp_k1, &prompt, &ca_legacy_pool, None).unwrap();
        let err_decode = decode_state(bad_kv_bytes.as_slice(), &fp_k1, &m_k1, kv_cfg, None)
            .err()
            .expect("kpool=1 payload with idx_pool must fail closed at decode_state");
        assert!(matches!(err_decode, Error::Format(_)), "expected Format error, got {err_decode:?}");

        let err_fwd = m_k1.forward(&[13], &mut ca_legacy_pool, false).unwrap_err();
        assert!(matches!(err_fwd, Error::Format(_)), "forward must refuse legacy idx_pool, got {err_fwd:?}");

        let err_batch = m_k1
            .forward_batch_tokens(&[&[13u32][..]], &mut [&mut ca_legacy_pool], false)
            .unwrap_err();
        assert!(matches!(err_batch, Error::Format(_)), "batch_decode must refuse legacy idx_pool, got {err_batch:?}");

        let ca_clean = decode_state(cur_bytes.as_slice(), &fp_k1, &m_k1, kv_cfg, None)
            .unwrap()
            .0
            .cache;
        let mut st_legacy_pool = st.clone();
        st_legacy_pool.idx_pool[0] = Some(fake_pool);
        let ms_bad = MtpState::Glm5(st_legacy_pool.clone());
        let mut bad_mtp_bytes = Vec::new();
        encode_state(&mut bad_mtp_bytes, "slot", &fp_k1, &prompt, &ca_clean, Some((&ms_bad, Some(&h_last)))).unwrap();
        let err_mtp_decode = decode_state(bad_mtp_bytes.as_slice(), &fp_k1, &m_k1, kv_cfg, Some(kv_cfg))
            .err()
            .expect("kpool=1 MTP payload with idx_pool must fail closed at decode_state");
        assert!(matches!(err_mtp_decode, Error::Format(_)), "expected Format error, got {err_mtp_decode:?}");

        let g5 = m_k1.glm5.as_ref().unwrap();
        let err_mtp_step = mtp.blocks[0]
            .forward_step(&m_k1, &g5.config, &h_last, &[13], Some((&mut st_legacy_pool, 0)), None, true)
            .unwrap_err();
        assert!(matches!(err_mtp_step, Error::Format(_)), "MTP step must refuse legacy idx_pool, got {err_mtp_step:?}");

        // Should-fix #2: hydrated `kpool == 1` producer caches must also reject missing `idx_k`,
        // non-`F32` `idx_k`, and wrong-batch `idx_k` (for both `KvCache` and `Glm5MtpState`),
        // while preserving legal empty MTP blocks.
        let mut ca_missing = decode_state(cur_bytes.as_slice(), &fp_k1, &m_k1, kv_cfg, None).unwrap().0.cache;
        ca_missing.qwen4_idx_k[0] = None;
        let mut b_missing = Vec::new();
        encode_state(&mut b_missing, "slot", &fp_k1, &prompt, &ca_missing, None).unwrap();
        assert!(matches!(
            decode_state(b_missing.as_slice(), &fp_k1, &m_k1, kv_cfg, None).err().unwrap(),
            Error::Format(_)
        ));

        let mut ca_f16 = decode_state(cur_bytes.as_slice(), &fp_k1, &m_k1, kv_cfg, None).unwrap().0.cache;
        ca_f16.qwen4_idx_k[0] = Some(ca_f16.qwen4_idx_k[0].as_ref().unwrap().try_astype(Dtype::F16).unwrap());
        let mut b_f16 = Vec::new();
        encode_state(&mut b_f16, "slot", &fp_k1, &prompt, &ca_f16, None).unwrap();
        assert!(matches!(
            decode_state(b_f16.as_slice(), &fp_k1, &m_k1, kv_cfg, None).err().unwrap(),
            Error::Format(_)
        ));

        let mut ca_bad_b = decode_state(cur_bytes.as_slice(), &fp_k1, &m_k1, kv_cfg, None).unwrap().0.cache;
        ca_bad_b.qwen4_idx_k[0] = Some(det_arr(777, &[2, 64, 16], 0.1, 0.0, dev));
        let mut b_bad_b = Vec::new();
        encode_state(&mut b_bad_b, "slot", &fp_k1, &prompt, &ca_bad_b, None).unwrap();
        assert!(matches!(
            decode_state(b_bad_b.as_slice(), &fp_k1, &m_k1, kv_cfg, None).err().unwrap(),
            Error::Format(_)
        ));

        for bad_st in [
            {
                let mut s = st.clone();
                s.idx_k[0] = None;
                s
            },
            {
                let mut s = st.clone();
                s.idx_k[0] = Some(s.idx_k[0].as_ref().unwrap().try_astype(Dtype::F16).unwrap());
                s
            },
            {
                let mut s = st.clone();
                s.idx_k[0] = Some(det_arr(778, &[2, 64, 16], 0.1, 0.0, dev));
                s
            },
        ] {
            let ms_inv = MtpState::Glm5(bad_st);
            let mut b_inv = Vec::new();
            encode_state(&mut b_inv, "slot", &fp_k1, &prompt, &ca_clean, Some((&ms_inv, Some(&h_last)))).unwrap();
            assert!(matches!(
                decode_state(b_inv.as_slice(), &fp_k1, &m_k1, kv_cfg, Some(kv_cfg)).err().unwrap(),
                Error::Format(_)
            ));
        }

        // Malformed latent stores (rank-0 scalar, short time extent, wrong latent width) must
        // return `Error::Format` rather than panicking on `shape[0]` in both main and MTP restore.
        let bad_mlas = [
            Array::scalar(0.0f32, dev).unwrap(),
            det_arr(779, &[1, 1, 2, 24], 0.1, 0.0, dev),
            det_arr(780, &[1, 1, 64, 8], 0.1, 0.0, dev),
        ];
        for bad_mla in &bad_mlas {
            let mut ca_bad_mla = decode_state(cur_bytes.as_slice(), &fp_k1, &m_k1, kv_cfg, None).unwrap().0.cache;
            ca_bad_mla.mla_kv[0] = Some(bad_mla.clone());
            let mut b_kv = Vec::new();
            encode_state(&mut b_kv, "slot", &fp_k1, &prompt, &ca_bad_mla, None).unwrap();
            assert!(matches!(
                decode_state(b_kv.as_slice(), &fp_k1, &m_k1, kv_cfg, None).err().unwrap(),
                Error::Format(_)
            ));

            let mut st_bad_mla = st.clone();
            st_bad_mla.mla_kv[0] = Some(bad_mla.clone());
            let ms_bad_mla = MtpState::Glm5(st_bad_mla);
            let mut b_mtp = Vec::new();
            encode_state(&mut b_mtp, "slot", &fp_k1, &prompt, &ca_clean, Some((&ms_bad_mla, Some(&h_last)))).unwrap();
            assert!(matches!(
                decode_state(b_mtp.as_slice(), &fp_k1, &m_k1, kv_cfg, Some(kv_cfg)).err().unwrap(),
                Error::Format(_)
            ));
        }

        // Legal empty MTP block (`mlen == 0`, `mla_kv == None`, `idx_k == None`) hydrates cleanly.
        let ms_empty = MtpState::Glm5(mtp.new_state(kv_cfg));
        let mut b_empty = Vec::new();
        encode_state(&mut b_empty, "slot", &fp_k1, &prompt, &ca_clean, Some((&ms_empty, Some(&h_last)))).unwrap();
        decode_state(b_empty.as_slice(), &fp_k1, &m_k1, kv_cfg, Some(kv_cfg)).unwrap();
    }
}

#[test]
fn mtp_refusals_leave_state_unchanged_and_retry_matches_clean_0ulp() {
    // Must-fix #1: refused `Scaling::Dynamic` and legacy `idx_pool` calls through public MTP
    // entry points (`populate_state_only` & `propose_draft_with_sampling`) must not mutate
    // `meta.lens`, `mla_kv`, or `idx_k`, and retrying after correcting the condition must match
    // a clean state 0-ULP (including multi-block MTP preflight when block 1 refuses).
    let kv_cfg = KvCacheConfig::default();
    let dyn_scaling = crate::rope::Scaling::Dynamic { factor: 2.0, max_position_embeddings: 4.0 };

    for dev in [Device::Cpu, Device::Gpu] {
        let mut model = tiny_glm54_model_with_kpool(dev, false, 1);
        let prompt = [1u32, 3, 5, 7, 9, 11];
        let mut ca = model.new_cache_with(kv_cfg).unwrap();
        ca.set_mtp_capture(true);
        let _ = model.forward(&prompt[..5], &mut ca, false).unwrap();
        let h_pre = ca.take_mtp_hidden().unwrap();
        let h_0_4 = h_pre.try_slice(1, 0, 4).unwrap();
        let h_4 = h_pre.try_slice(1, 4, 5).unwrap();

        // Clean reference state + clean proposal (never saw any refusal).
        let mut st_clean = model.glm5.as_ref().unwrap().mtp.as_ref().unwrap().new_state(kv_cfg);
        model
            .glm5
            .as_ref()
            .unwrap()
            .mtp
            .as_ref()
            .unwrap()
            .populate_state_only(&model, &h_0_4, &prompt[1..5], &mut st_clean)
            .unwrap();
        let clean_mla_4 = st_clean.mla_kv[0].as_ref().unwrap().try_slice(2, 0, 4).unwrap().to_bits().unwrap();
        let clean_idx_4 = st_clean.idx_k[0].as_ref().unwrap().try_slice(1, 0, 4).unwrap().to_bits().unwrap();
        let clean_draft = model
            .glm5
            .as_ref()
            .unwrap()
            .mtp
            .as_ref()
            .unwrap()
            .propose_draft_with_sampling(&model, &h_4, prompt[5], &mut st_clean, &[], 3, None, None, 0.0)
            .unwrap();
        let clean_mla_5 = st_clean.mla_kv[0].as_ref().unwrap().try_slice(2, 0, 5).unwrap().to_bits().unwrap();
        let clean_idx_5 = st_clean.idx_k[0].as_ref().unwrap().try_slice(1, 0, 5).unwrap().to_bits().unwrap();

        // 1. Fresh state + `Scaling::Dynamic` on `populate_state_only`: must stay empty & retry 0-ULP!
        let mut st_fresh = model.glm5.as_ref().unwrap().mtp.as_ref().unwrap().new_state(kv_cfg);
        model.config.rope_scaling = dyn_scaling.clone();
        let err_dyn_fresh = model
            .glm5
            .as_ref()
            .unwrap()
            .mtp
            .as_ref()
            .unwrap()
            .populate_state_only(&model, &h_0_4, &prompt[1..5], &mut st_fresh)
            .unwrap_err();
        assert!(matches!(err_dyn_fresh, Error::Unsupported(_)));
        assert_eq!(st_fresh.len(), 0, "{dev:?}: refused fresh populate must leave len == 0");
        assert!(st_fresh.mla_kv[0].is_none() && st_fresh.idx_k[0].is_none());

        model.config.rope_scaling = crate::rope::Scaling::None;
        model
            .glm5
            .as_ref()
            .unwrap()
            .mtp
            .as_ref()
            .unwrap()
            .populate_state_only(&model, &h_0_4, &prompt[1..5], &mut st_fresh)
            .unwrap();
        assert_eq!(st_fresh.len(), 4);
        assert_eq!(st_fresh.mla_kv[0].as_ref().unwrap().try_slice(2, 0, 4).unwrap().to_bits().unwrap(), clean_mla_4);
        assert_eq!(st_fresh.idx_k[0].as_ref().unwrap().try_slice(1, 0, 4).unwrap().to_bits().unwrap(), clean_idx_4);

        // 2. Populated state + `Scaling::Dynamic` on `propose_draft_with_sampling`: must leave len==4 & bits intact!
        model.config.rope_scaling = dyn_scaling.clone();
        let err_dyn_prop = model
            .glm5
            .as_ref()
            .unwrap()
            .mtp
            .as_ref()
            .unwrap()
            .propose_draft_with_sampling(&model, &h_4, prompt[5], &mut st_fresh, &[], 3, None, None, 0.0)
            .unwrap_err();
        assert!(matches!(err_dyn_prop, Error::Unsupported(_)));
        assert_eq!(st_fresh.len(), 4, "{dev:?}: refused Dynamic propose must leave len == 4");
        assert_eq!(st_fresh.mla_kv[0].as_ref().unwrap().try_slice(2, 0, 4).unwrap().to_bits().unwrap(), clean_mla_4);
        assert_eq!(st_fresh.idx_k[0].as_ref().unwrap().try_slice(1, 0, 4).unwrap().to_bits().unwrap(), clean_idx_4);

        // 3. Populated state + legacy `idx_pool = Some(...)` on `propose_draft_with_sampling`:
        //    must leave len==4 & bits intact, then clearing `idx_pool` retries 0-ULP!
        model.config.rope_scaling = crate::rope::Scaling::None;
        st_fresh.idx_pool[0] = Some(det_arr(888, &[1, 1, 4, 16], 0.1, 0.0, dev));
        let err_leg_prop = model
            .glm5
            .as_ref()
            .unwrap()
            .mtp
            .as_ref()
            .unwrap()
            .propose_draft_with_sampling(&model, &h_4, prompt[5], &mut st_fresh, &[], 3, None, None, 0.0)
            .unwrap_err();
        assert!(matches!(err_leg_prop, Error::Format(_)));
        assert_eq!(st_fresh.len(), 4, "{dev:?}: refused legacy idx_pool propose must leave len == 4");
        assert_eq!(st_fresh.mla_kv[0].as_ref().unwrap().try_slice(2, 0, 4).unwrap().to_bits().unwrap(), clean_mla_4);
        assert_eq!(st_fresh.idx_k[0].as_ref().unwrap().try_slice(1, 0, 4).unwrap().to_bits().unwrap(), clean_idx_4);

        st_fresh.idx_pool[0] = None;
        let retry_draft = model
            .glm5
            .as_ref()
            .unwrap()
            .mtp
            .as_ref()
            .unwrap()
            .propose_draft_with_sampling(&model, &h_4, prompt[5], &mut st_fresh, &[], 3, None, None, 0.0)
            .unwrap();
        assert_eq!(retry_draft, clean_draft, "{dev:?}: retry draft after refusal must match clean 0-ULP");
        assert_eq!(st_fresh.len(), 5);
        assert_eq!(st_fresh.mla_kv[0].as_ref().unwrap().try_slice(2, 0, 5).unwrap().to_bits().unwrap(), clean_mla_5);
        assert_eq!(st_fresh.idx_k[0].as_ref().unwrap().try_slice(1, 0, 5).unwrap().to_bits().unwrap(), clean_idx_5);

        // 4. Multi-block MTP preflight: block 1 has legacy `idx_pool`, block 0 is clean.
        //    `populate_state_only` must refuse BEFORE advancing block 0!
        let mut model2 = tiny_glm54_model_with_kpool(dev, false, 1);
        let blk1 = tiny_glm54_model_with_kpool(dev, false, 1)
            .glm5
            .unwrap()
            .mtp
            .unwrap()
            .blocks
            .pop()
            .unwrap();
        model2.glm5.as_mut().unwrap().mtp.as_mut().unwrap().blocks.push(blk1);
        let mut st2 = model2.glm5.as_ref().unwrap().mtp.as_ref().unwrap().new_state(kv_cfg);
        st2.idx_pool[1] = Some(det_arr(889, &[1, 1, 1, 16], 0.1, 0.0, dev));
        let err_b2 = model2
            .glm5
            .as_ref()
            .unwrap()
            .mtp
            .as_ref()
            .unwrap()
            .populate_state_only(&model2, &h_0_4, &prompt[1..5], &mut st2)
            .unwrap_err();
        assert!(matches!(err_b2, Error::Format(_)));
        assert_eq!(st2.meta.lens, vec![0, 0], "{dev:?}: multi-block preflight must not advance block 0");
        assert!(st2.mla_kv[0].is_none() && st2.idx_k[0].is_none());

        st2.idx_pool[1] = None;
        model2
            .glm5
            .as_ref()
            .unwrap()
            .mtp
            .as_ref()
            .unwrap()
            .populate_state_only(&model2, &h_0_4, &prompt[1..5], &mut st2)
            .unwrap();
        assert_eq!(st2.meta.lens, vec![4, 3]);
        assert_eq!(st2.mla_kv[0].as_ref().unwrap().try_slice(2, 0, 4).unwrap().to_bits().unwrap(), clean_mla_4);
        assert_eq!(st2.idx_k[0].as_ref().unwrap().try_slice(1, 0, 4).unwrap().to_bits().unwrap(), clean_idx_4);
    }
}
