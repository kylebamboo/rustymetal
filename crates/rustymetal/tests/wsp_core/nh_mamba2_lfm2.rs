#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Deterministic CPU/GPU `0-ULP` probes, read-only post-block residual taps, LIFO rollback,
//! §10 finite-difference directional slope proofs, 2-direction MGS protection, frozen denylist,
//! covariance/state guards, and CoW GGUF roundtrip for `wsp-nh-mamba2-lfm2` (Nemotron-H & LFM2).

use crate::nh_mamba2_lfm2_fixtures::{
    LFM2_OFFLOAD_ERR, MAPPED_REFUSAL, NH_ROUTED_ERR, assert_full_axis_masked_zero,
    attach_w0_identity, contrast_dir_f64, exact_logits_bits, full_axis_attn_weights_oracle_f32,
    lin_bits, safe_err, write_lfm2_moe_gguf, write_nh_gguf, write_nh_suffix_poison_gguf,
};
use crate::tmp_path::TmpPath;
use crate::{TELEMETRY_LOCK, err_msg};
use rustymetal::gguf::{Gguf, GgufLoadOptions};
use rustymetal::nemotron_h::NhMixer;
use rustymetal::nn::{Linear, LlamaModel};
use rustymetal::offload::{OffloadMode, OffloadOptions};
use rustymetal::steer::{MlpActivationKind, PositionTarget, ResidualSteer, SteerOp};
use rustymetal::wsp::edit_bundle::{SafeTargetClass, classify_edit_target};
use rustymetal::wsp::ops::check_safe_target_name;
use rustymetal::wsp::report::replay_edits_json;
use rustymetal::wsp::{
    ColumnTarget, CovBuildConfig, CovTargetMode, EditOp, ExpertTarget, TensorTarget,
    WeightEditSession, build_cov_cache, check_wsp_supported, detach_mapped_float_wsp_targets,
    dot_f64, locate_attention_heads, locate_attention_heads_differential, locate_down_proj_columns,
    locate_moe_expert_columns, mean_attention_o_input_t0, mean_shared_expert_act_t0, normalize_f64,
    save_patched_gguf_cow,
};
use rustymetal::{Array, Device, Error, ExecMode};

#[test]
fn nh_probes_taps_and_edits_0ulp() {
    let _g = TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let work = TmpPath::dir("wsp-nh-core", "work");
    let (dense_p, moe_p, lat_p, suffix_p) = (work.join("d.gguf"), work.join("e.gguf"), work.join("l.gguf"), work.join("suf.gguf"));
    write_nh_gguf(&dense_p, "MAF", false, false, 0xA101, None);
    write_nh_gguf(&moe_p, "MAE", true, false, 0xA102, None);
    write_nh_gguf(&lat_p, "MAE", true, true, 0xA103, None);
    let (p_emb, p_norm, p_wq, p_wk) = write_nh_suffix_poison_gguf(&suffix_p);

    let mut mg = Gguf::open(&dense_p, Device::Gpu).unwrap().load_model().unwrap();
    let mut mc = Gguf::open(&dense_p, Device::Cpu).unwrap().load_model().unwrap();
    check_wsp_supported(&mg).unwrap();

    let (toks, qpos) = ([3u32, 11, 5, 19, 7, 2], [1usize, 4]);
    mg.exec_mode = ExecMode::Fast;
    let aw_g = mg.attention_weights_at(&toks, &[2, 1, 0, 1], &qpos, 1).unwrap();
    let aw_c = mc.attention_weights_at(&toks, &[2, 1, 0, 1], &qpos, 4).unwrap();
    assert!(aw_g[0].is_none() && aw_g[2].is_none() && aw_c[0].is_none() && aw_c[2].is_none());
    let (aw_g1, aw_c1) = (aw_g[1].as_ref().unwrap(), aw_c[1].as_ref().unwrap());
    assert_full_axis_masked_zero(aw_g1, 4, &qpos, toks.len());
    assert_full_axis_masked_zero(aw_c1, 4, &qpos, toks.len());
    assert_eq!(aw_g1.weights.to_bits().unwrap(), aw_c1.weights.to_bits().unwrap());
    assert_eq!(aw_g1.weights.to_bits().unwrap(), aw_g[3].as_ref().unwrap().weights.to_bits().unwrap());

    let ao_g = mg.attention_o_inputs_at(&toks, &[0, 1, 2], Some(&qpos), 1).unwrap();
    let ao_c = mc.attention_o_inputs_at(&toks, &[0, 1, 2], Some(&qpos), 4).unwrap();
    assert!(ao_g[2].is_none() && ao_c[2].is_none());
    for idx in [0usize, 1] {
        let (og, oc) = (ao_g[idx].as_ref().unwrap(), ao_c[idx].as_ref().unwrap());
        assert_eq!((og.num_heads, og.head_dim), (4, 8));
        assert_eq!(og.o_input.to_bits().unwrap(), oc.o_input.to_bits().unwrap());
    }
    let mlp_g = mg.mlp_activations_at(&toks, &[2], Some(&qpos), 1).unwrap();
    let mlp_c = mc.mlp_activations_at(&toks, &[2], Some(&qpos), 4).unwrap();
    let (MlpActivationKind::Dense { act: ag }, MlpActivationKind::Dense { act: ac }) = (&mlp_g[0].kind, &mlp_c[0].kind) else { panic!("expected Dense") };
    assert_eq!(ag.to_bits().unwrap(), ac.to_bits().unwrap());
    assert_eq!(err_msg(mc.mlp_activations_at(&toks, &[0], None, 1).err().unwrap()), "mlp_activations_at: layer 0 is Mamba (no MLP/MoE sublayer)");
    assert_eq!(err_msg(mc.mlp_activations_at(&toks, &[1], None, 1).err().unwrap()), "mlp_activations_at: layer 1 is Attention (no MLP/MoE sublayer)");

    // Post-block residual taps (both ordinary & _exact pinned Exact: 0-ULP GPU(Fast) == CPU(Exact)).
    let hs_g_ord = mg.hidden_states_at(&toks, &[0, 1, 2]).unwrap();
    let hs_g = mg.hidden_states_at_exact(&toks, &[0, 1, 2]).unwrap();
    let hs_c = mc.hidden_states_at_exact(&toks, &[0, 1, 2]).unwrap();
    mg.exec_mode = ExecMode::Exact;
    for l in 0..3 {
        assert_eq!(hs_g_ord[l].to_bits().unwrap(), hs_c[l].to_bits().unwrap());
        assert_eq!(hs_g[l].to_bits().unwrap(), hs_c[l].to_bits().unwrap());
    }
    assert_eq!(err_msg(mc.hidden_states_at(&[], &[0]).unwrap_err()), "hidden_states_at needs at least one token");
    assert_eq!(err_msg(mc.hidden_states_at_exact(&[], &[0]).unwrap_err()), "hidden_states_at_exact needs at least one token");
    assert_eq!(hs_c[2].to_bits().unwrap(), mc.hidden_states(&toks).unwrap().to_bits().unwrap());
    let full_o0 = mc.attention_o_inputs_at(&toks, &[0], None, 1).unwrap()[0].clone().unwrap().o_input;
    let m0_out = match &mc.nemotron_h.as_ref().unwrap().layers[0].mixer {
        NhMixer::Mamba(m) => m.out_proj.forward_with(&full_o0, rustymetal::MatmulImpl::Exact).unwrap(),
        _ => unreachable!(),
    };
    let recon0 = mc.embed.forward(&toks, Device::Cpu).unwrap().try_binary(&m0_out, rustymetal::BinaryOp::Add).unwrap();
    assert_eq!(recon0.to_bits().unwrap(), hs_c[0].to_bits().unwrap());
    assert!(err_msg(mc.steerable_layers().unwrap_err()).contains("Nemotron-H"));
    assert!(err_msg(mc.pre_mlp_states_at(&toks, &[2]).unwrap_err()).contains("Nemotron-H"));

    // Suffix +Inf-poisoned key strictly AFTER max(query_positions): independent full-axis oracle
    // yields canonical NaN words (`0x7fc0_0000`) matching Fast-configured GPU & Exact CPU bitwise.
    let mut pg = Gguf::open(&suffix_p, Device::Gpu).unwrap().load_model().unwrap();
    pg.exec_mode = ExecMode::Fast;
    let pc = Gguf::open(&suffix_p, Device::Cpu).unwrap().load_model().unwrap();
    let oracle_nan = full_axis_attn_weights_oracle_f32(
        &p_emb, &p_norm, &p_wq, &p_wk, 32, 4, 2, 8, 1e-5, &[0, 1, 2], &[0, 1], Some(2),
    );
    assert!(oracle_nan.iter().all(|&b| b == 0x7fc0_0000), "oracle must yield canonical NaN words");
    let tap_pg = pg.attention_weights_at(&[0, 1, 2], &[0], &[0, 1], 1).unwrap()[0].clone().unwrap();
    let tap_pc = pc.attention_weights_at(&[0, 1, 2], &[0], &[0, 1], 1).unwrap()[0].clone().unwrap();
    assert_eq!((tap_pg.key_offset, tap_pc.key_offset), (0, 0));
    assert_eq!(tap_pg.weights.shape(), &[4, 2, 3]);
    assert_eq!(tap_pc.weights.shape(), &[4, 2, 3]);
    assert_eq!(tap_pg.weights.to_bits().unwrap(), oracle_nan);
    assert_eq!(tap_pc.weights.to_bits().unwrap(), oracle_nan);
    // Same independent oracle on finite prefix `[0, 1]` confirms exact non-NaN full-axis weights.
    let oracle_fin = full_axis_attn_weights_oracle_f32(
        &p_emb, &p_norm, &p_wq, &p_wk, 32, 4, 2, 8, 1e-5, &[0, 1], &[0], None,
    );
    let tap_fin_g = pg.attention_weights_at(&[0, 1], &[0], &[0], 1).unwrap()[0].clone().unwrap();
    assert_full_axis_masked_zero(&tap_fin_g, 4, &[0], 2);
    assert_eq!(tap_fin_g.weights.to_bits().unwrap(), oracle_fin);

    let mut steered = Gguf::open(&dense_p, Device::Cpu).unwrap().load_model().unwrap();
    steered.steer = Some(ResidualSteer::new(0, PositionTarget::All, SteerOp::AddDirection {
        dir: Array::from_slice(&[0.0_f32; 32], &[32], Device::Cpu).unwrap(), alpha: 1.0,
    }).unwrap());
    assert!(matches!(steered.attention_o_inputs_at(&toks, &[0], None, 1), Err(Error::Unsupported(_))));
    assert!(matches!(steered.hidden_states_at(&toks, &[0]), Err(Error::Unsupported(_))));

    // Mapped-storage refusal -> scoped detach leaves frozen SSM/latent/routed-down mapped.
    let nh_gg = Gguf::open(&lat_p, Device::Cpu).unwrap();
    let mut m_lat = nh_gg.load_model().unwrap();
    {
        let nh = m_lat.nemotron_h.as_mut().unwrap();
        if let NhMixer::Mamba(m) = &mut nh.layers[0].mixer {
            m.in_proj = Linear::Dense { w: nh_gg.array("blk.0.ssm_in.weight").unwrap(), bias: None };
            m.out_proj = Linear::Dense { w: nh_gg.array("blk.0.ssm_out.weight").unwrap(), bias: None };
        }
        if let NhMixer::Moe(m) = &mut nh.layers[2].mixer {
            m.down = rustymetal::moe::Experts::Dense { w: nh_gg.array("blk.2.ffn_down_exps.weight").unwrap() };
            m.shared_down = Linear::Dense { w: nh_gg.array("blk.2.ffn_down_shexp.weight").unwrap(), bias: None };
        }
    }
    let mut pre = WeightEditSession::new(&m_lat).unwrap();
    assert_eq!(err_msg(pre.apply(&mut m_lat, &EditOp::ScaleColumns { layer: 0, target: ColumnTarget::LinearAttnOut, cols: vec![0], scale: 0.5 }).unwrap_err()), MAPPED_REFUSAL);
    drop(pre);
    assert_eq!(detach_mapped_float_wsp_targets(&mut m_lat).unwrap(), 2);
    if let NhMixer::Mamba(m) = &m_lat.nemotron_h.as_ref().unwrap().layers[0].mixer {
        assert!(matches!(&m.in_proj, Linear::Dense { w, .. } if w.is_mapped_weight()));
        assert!(matches!(&m.out_proj, Linear::Dense { w, .. } if !w.is_mapped_weight()));
    }
    if let NhMixer::Moe(m) = &m_lat.nemotron_h.as_ref().unwrap().layers[2].mixer {
        assert!(matches!(&m.down, rustymetal::moe::Experts::Dense { w } if w.is_mapped_weight()));
        assert!(matches!(&m.shared_down, Linear::Dense { w, .. } if !w.is_mapped_weight()));
    }

    // Cross-mixer refusals, routed MoeDown refused even with opt-in, LIFO rollback 0-ULP.
    let mut sess = WeightEditSession::new(&mc).unwrap();
    assert_eq!(err_msg(sess.apply(&mut mc, &EditOp::ScaleColumns { layer: 0, target: ColumnTarget::AttnOut, cols: vec![0], scale: 0.5 }).unwrap_err()), "layer 0 is NhMixer::Mamba (no AttnOut o_proj)");
    assert_eq!(err_msg(sess.apply(&mut mc, &EditOp::ScaleAttentionHead { layer: 0, head: 0, scale: 0.5 }).unwrap_err()), "layer 0 is NhMixer::Mamba (no AttnOut o_proj)");
    assert_eq!(err_msg(sess.apply(&mut mc, &EditOp::ScaleColumns { layer: 1, target: ColumnTarget::LinearAttnOut, cols: vec![0], scale: 0.5 }).unwrap_err()), "layer 1 is NhMixer::Attention (no linear_attn.out_proj)");
    let orig_logits = exact_logits_bits(&mc, &toks);
    let orig_m0 = match &mc.nemotron_h.as_ref().unwrap().layers[0].mixer { NhMixer::Mamba(m) => lin_bits(&m.out_proj), _ => unreachable!() };
    sess.snapshot();
    sess.apply(&mut mc, &EditOp::ScaleColumns { layer: 0, target: ColumnTarget::LinearAttnOut, cols: vec![0, 3], scale: 0.5 }).unwrap();
    sess.apply(&mut mc, &EditOp::ScaleAttentionHead { layer: 1, head: 1, scale: 0.75 }).unwrap();
    sess.apply(&mut mc, &EditOp::AddRank1 { layer: 2, target: ColumnTarget::DenseMlp, cols: vec![0, 2], u_f32: vec![0.1; 32], v_f32: vec![1.0, -0.5], alpha: 0.5 }).unwrap();
    assert_ne!(exact_logits_bits(&mc, &toks), orig_logits);
    assert!(sess.rollback(&mut mc).unwrap());
    assert_eq!(exact_logits_bits(&mc, &toks), orig_logits);
    assert_eq!(match &mc.nemotron_h.as_ref().unwrap().layers[0].mixer { NhMixer::Mamba(m) => lin_bits(&m.out_proj), _ => unreachable!() }, orig_m0);

    // Resident NH MoE (latent & non-latent): 0-ULP GPU(Fast) == CPU(Exact) on moe_probed_exact
    // (`idx`, `weights`, `expert_act`, `shared_act`) and post-block residuals, plus routed refusal.
    for p in [&moe_p, &lat_p] {
        let mut m = Gguf::open(p, Device::Cpu).unwrap().load_model().unwrap();
        let mut m_gpu = Gguf::open(p, Device::Gpu).unwrap().load_model().unwrap();
        m_gpu.exec_mode = ExecMode::Fast;
        let tap_c = m.mlp_activations_at(&toks, &[2], Some(&qpos), 1).unwrap();
        let tap_g = m_gpu.mlp_activations_at(&toks, &[2], Some(&qpos), 1).unwrap();
        let (
            MlpActivationKind::Moe { idx: ic, weights: wc, expert_act: ac, shared_act: Some(sc), shared_gate: None },
            MlpActivationKind::Moe { idx: ig, weights: wg, expert_act: ag, shared_act: Some(sg), shared_gate: None },
        ) = (&tap_c[0].kind, &tap_g[0].kind) else { panic!("expected NH Moe tap with shared_act") };
        assert_eq!(ig.to_bits().unwrap(), ic.to_bits().unwrap());
        assert_eq!(wg.to_bits().unwrap(), wc.to_bits().unwrap());
        assert_eq!(ag.to_bits().unwrap(), ac.to_bits().unwrap());
        assert_eq!(sg.to_bits().unwrap(), sc.to_bits().unwrap());
        let hs_mc = m.hidden_states_at_exact(&toks, &[0, 1, 2]).unwrap();
        let hs_mg_ord = m_gpu.hidden_states_at(&toks, &[0, 1, 2]).unwrap();
        let hs_mg_ex = m_gpu.hidden_states_at_exact(&toks, &[0, 1, 2]).unwrap();
        for l in 0..3 {
            assert_eq!(hs_mg_ord[l].to_bits().unwrap(), hs_mc[l].to_bits().unwrap());
            assert_eq!(hs_mg_ex[l].to_bits().unwrap(), hs_mc[l].to_bits().unwrap());
        }
        let mut s = WeightEditSession::new(&m).unwrap();
        let op = EditOp::ScaleExpertColumns { layer: 2, target: ExpertTarget::MoeDown, expert: 0, cols: vec![0], scale: 0.5 };
        assert_eq!(err_msg(s.apply(&mut m, &op).unwrap_err()), safe_err("layer.2.moe_down.expert.0"));
        s.set_allow_routed_experts(true);
        assert_eq!(err_msg(s.apply(&mut m, &op).unwrap_err()), NH_ROUTED_ERR);
        assert_eq!(err_msg(locate_moe_expert_columns(&m, 2, ExpertTarget::MoeDown, &vec![1.0; 32], &tap_c[0], &tap_c[0], 2).unwrap_err()), NH_ROUTED_ERR);
        s.snapshot();
        s.apply(&mut m, &EditOp::ScaleColumns { layer: 2, target: ColumnTarget::SharedExpert, cols: vec![0, 1], scale: 0.5 }).unwrap();
        assert!(s.rollback(&mut m).unwrap());
    }
    let off_nh = Gguf::open(&moe_p, Device::Gpu).unwrap().load_model_with_offload(
        GgufLoadOptions::default(), &OffloadOptions { mode: OffloadMode::Layer, ..Default::default() },
    ).unwrap();
    assert_eq!(err_msg(off_nh.mlp_activations_at(&toks, &[2], None, 1).err().unwrap()), "wsp: exact pre-down probes are not supported for offloaded Nemotron-H experts");
}

#[test]
fn lfm2_probes_taps_resident_moe_and_cow_gguf_0ulp() {
    let _g = TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let work = TmpPath::dir("wsp-lfm2-core", "work");
    let (lfm_p, nh_p) = (work.join("lfm2moe.gguf"), work.join("nh_moe.gguf"));
    write_lfm2_moe_gguf(&lfm_p, 0xB201);
    write_nh_gguf(&nh_p, "MAE", true, false, 0xB202, None);

    let mut mg = Gguf::open(&lfm_p, Device::Gpu).unwrap().load_model().unwrap();
    let mut mc = Gguf::open(&lfm_p, Device::Cpu).unwrap().load_model().unwrap();
    check_wsp_supported(&mg).unwrap();

    let (toks, qpos) = ([2u32, 9, 14, 6, 21, 4], [1usize, 4]);
    mg.exec_mode = ExecMode::Fast;
    let aw_g = mg.attention_weights_at(&toks, &[0, 1, 2, 3], &qpos, 1).unwrap();
    let aw_c = mc.attention_weights_at(&toks, &[0, 1, 2, 3], &qpos, 4).unwrap();
    assert!(aw_g[0].is_none() && aw_g[1].is_none() && aw_g[3].is_none());
    assert_full_axis_masked_zero(aw_g[2].as_ref().unwrap(), 4, &qpos, toks.len());
    assert_full_axis_masked_zero(aw_c[2].as_ref().unwrap(), 4, &qpos, toks.len());
    assert_eq!(aw_g[2].as_ref().unwrap().weights.to_bits().unwrap(), aw_c[2].as_ref().unwrap().weights.to_bits().unwrap());

    let ao_g = mg.attention_o_inputs_at(&toks, &[0, 1, 2, 3], Some(&qpos), 1).unwrap();
    let ao_c = mc.attention_o_inputs_at(&toks, &[0, 1, 2, 3], Some(&qpos), 4).unwrap();
    assert!(ao_g[1].is_none() && ao_g[3].is_none());
    assert_eq!((ao_g[0].as_ref().unwrap().num_heads, ao_g[0].as_ref().unwrap().head_dim), (1, 32));
    assert_eq!((ao_g[2].as_ref().unwrap().num_heads, ao_g[2].as_ref().unwrap().head_dim), (4, 8));
    assert_eq!(ao_g[0].as_ref().unwrap().o_input.to_bits().unwrap(), ao_c[0].as_ref().unwrap().o_input.to_bits().unwrap());
    assert_eq!(ao_g[2].as_ref().unwrap().o_input.to_bits().unwrap(), ao_c[2].as_ref().unwrap().o_input.to_bits().unwrap());

    let mlp_g = mg.mlp_activations_at(&toks, &[1, 3], Some(&qpos), 1).unwrap();
    let mlp_c = mc.mlp_activations_at(&toks, &[1, 3], Some(&qpos), 4).unwrap();
    let (MlpActivationKind::Dense { act: dg }, MlpActivationKind::Dense { act: dc }) = (&mlp_g[0].kind, &mlp_c[0].kind) else { panic!("expected Dense") };
    assert_eq!(dg.to_bits().unwrap(), dc.to_bits().unwrap());
    let (MlpActivationKind::Moe { idx: ig, weights: wg, expert_act: ag, shared_act: None, .. }, MlpActivationKind::Moe { idx: ic, weights: wc, expert_act: ac, shared_act: None, .. }) = (&mlp_g[1].kind, &mlp_c[1].kind) else { panic!("expected Moe") };
    assert_eq!(ig.to_bits().unwrap(), ic.to_bits().unwrap());
    assert_eq!(wg.to_bits().unwrap(), wc.to_bits().unwrap());
    assert_eq!(ag.to_bits().unwrap(), ac.to_bits().unwrap());
    assert_eq!(err_msg(mc.mlp_activations_at(&toks, &[0], None, 1).err().unwrap()), "mlp_activations_at: layer 0 is Conv (no MLP/MoE sublayer)");
    assert_eq!(err_msg(mc.mlp_activations_at(&toks, &[2], None, 1).err().unwrap()), "mlp_activations_at: layer 2 is Attention (no MLP/MoE sublayer)");

    // Both `hidden_states_at` and `hidden_states_at_exact` pinned Exact on Fast-configured GPU LFM2-MoE.
    let hs_g_ord = mg.hidden_states_at(&toks, &[0, 1, 2, 3]).unwrap();
    let hs_g = mg.hidden_states_at_exact(&toks, &[0, 1, 2, 3]).unwrap();
    let hs_c_ord = mc.hidden_states_at(&toks, &[0, 1, 2, 3]).unwrap();
    let hs_c = mc.hidden_states_at_exact(&toks, &[0, 1, 2, 3]).unwrap();
    mg.exec_mode = ExecMode::Exact;
    for l in 0..4 {
        assert_eq!(hs_g_ord[l].to_bits().unwrap(), hs_c[l].to_bits().unwrap());
        assert_eq!(hs_g[l].to_bits().unwrap(), hs_c[l].to_bits().unwrap());
        assert_eq!(hs_c_ord[l].to_bits().unwrap(), hs_c[l].to_bits().unwrap());
    }
    assert_eq!(hs_c[3].to_bits().unwrap(), mc.hidden_states(&toks).unwrap().to_bits().unwrap());
    assert!(err_msg(mc.steerable_layers().unwrap_err()).contains("LFM2"));
    assert!(err_msg(mc.pre_mlp_states_at(&toks, &[1]).unwrap_err()).contains("LFM2"));

    // Default-frozen routed MoeDown -> opt-in resident LFM2 MoeDown + physical GGUF names + CoW roundtrip.
    let mut sess = WeightEditSession::new(&mc).unwrap();
    let moe_op = EditOp::ScaleExpertColumns { layer: 3, target: ExpertTarget::MoeDown, expert: 0, cols: vec![0, 2], scale: 0.5 };
    assert_eq!(err_msg(sess.apply(&mut mc, &moe_op).unwrap_err()), safe_err("layer.3.moe_down.expert.0"));
    sess.set_allow_routed_experts(true);
    let orig_logits = exact_logits_bits(&mc, &toks);
    sess.snapshot();
    sess.apply(&mut mc, &moe_op).unwrap();
    assert!(sess.rollback(&mut mc).unwrap());
    assert_eq!(exact_logits_bits(&mc, &toks), orig_logits);

    // Empty / rolled-back session must still enforce CoW `general.architecture` before staging.
    let sentinel_p = work.join("sentinel.gguf");
    let sentinel_bytes = b"SENTINEL_EXISTING_OUTPUT_MUST_STAY_BYTE_IDENTICAL";
    std::fs::write(&sentinel_p, sentinel_bytes).unwrap();
    assert_eq!(
        err_msg(save_patched_gguf_cow(&nh_p, &sentinel_p, &mc, &sess).unwrap_err()),
        "save_patched_gguf_cow: expected LFM2 general.architecture, got \"nemotron_h_moe\"",
    );
    assert_eq!(std::fs::read(&sentinel_p).unwrap(), sentinel_bytes);

    for op in [
        EditOp::ScaleColumns { layer: 0, target: ColumnTarget::LinearAttnOut, cols: vec![0, 5], scale: 0.5 },
        EditOp::ScaleColumns { layer: 1, target: ColumnTarget::DenseMlp, cols: vec![1, 3], scale: 0.75 },
        EditOp::ScaleAttentionHead { layer: 2, head: 1, scale: 0.5 },
        moe_op.clone(),
    ] {
        sess.apply(&mut mc, &op).unwrap();
    }
    let edits_text = sess.edits_json();
    for want in ["\"blk.0.shortconv.out_proj.weight\"", "\"blk.0.ffn_down.weight\"", "\"blk.1.attn_output.weight\"", "\"blk.1.ffn_down_exps.weight\""] {
        assert!(edits_text.contains(want), "missing {want} in {edits_text}");
    }
    let edited_logits = exact_logits_bits(&mc, &toks);
    let out_lfm = work.join("lfm2_patched.gguf");
    assert_eq!(save_patched_gguf_cow(&lfm_p, &out_lfm, &mc, &sess).unwrap().tensors_patched, 4);
    assert_eq!(exact_logits_bits(&Gguf::open(&out_lfm, Device::Cpu).unwrap().load_model().unwrap(), &toks), edited_logits);
    assert!(replay_edits_json(&mut mg, None, &edits_text).is_err());
    let _rs = WeightEditSession::replay_edits_json_with_routed_experts(&mut mg, None, &edits_text, true).unwrap();
    assert_eq!(exact_logits_bits(&mg, &toks), edited_logits);

    // Offloaded LFM2 fixture: probe, direct opt-in apply, and mixed replay all return pinned error
    // and mixed replay leaves mapped spine targets untouched (zero detachment before prevalidation fails).
    let off_gg = Gguf::open(&lfm_p, Device::Gpu).unwrap();
    let mut off_lfm = off_gg.load_model_with_offload(
        GgufLoadOptions::default(), &OffloadOptions { mode: OffloadMode::Layer, ..Default::default() },
    ).unwrap();
    if let NhMixer::Conv(c) = &mut off_lfm.nemotron_h.as_mut().unwrap().layers[0].mixer {
        c.out_proj = Linear::Dense { w: off_gg.array("blk.0.shortconv.out_proj.weight").unwrap(), bias: None };
        assert!(matches!(&c.out_proj, Linear::Dense { w, .. } if w.is_mapped_weight()));
    }
    assert_eq!(err_msg(off_lfm.mlp_activations_at(&toks, &[3], None, 1).err().unwrap()), LFM2_OFFLOAD_ERR);
    let mut off_sess = WeightEditSession::new(&off_lfm).unwrap();
    off_sess.set_allow_routed_experts(true);
    assert_eq!(err_msg(off_sess.apply(&mut off_lfm, &moe_op).unwrap_err()), LFM2_OFFLOAD_ERR);
    drop(off_sess);
    assert_eq!(
        err_msg(WeightEditSession::replay_edits_json_with_routed_experts(&mut off_lfm, None, &edits_text, true).err().unwrap()),
        LFM2_OFFLOAD_ERR,
    );
    if let NhMixer::Conv(c) = &off_lfm.nemotron_h.as_ref().unwrap().layers[0].mixer {
        assert!(matches!(&c.out_proj, Linear::Dense { w, .. } if w.is_mapped_weight()), "mapped spine target must stay mapped after refused replay");
    }

    let mut nh_m = Gguf::open(&nh_p, Device::Cpu).unwrap().load_model().unwrap();
    let mut nh_s = WeightEditSession::new(&nh_m).unwrap();
    nh_s.snapshot();
    nh_s.apply(&mut nh_m, &EditOp::ScaleColumns { layer: 0, target: ColumnTarget::LinearAttnOut, cols: vec![0], scale: 0.5 }).unwrap();
    assert!(nh_s.rollback(&mut nh_m).unwrap());
    assert_eq!(
        err_msg(save_patched_gguf_cow(&lfm_p, &sentinel_p, &nh_m, &nh_s).unwrap_err()),
        "save_patched_gguf_cow: expected Nemotron-H general.architecture, got \"lfm2moe\"",
    );
    assert_eq!(std::fs::read(&sentinel_p).unwrap(), sentinel_bytes);

    for op in [
        EditOp::ScaleColumns { layer: 0, target: ColumnTarget::LinearAttnOut, cols: vec![0, 2], scale: 0.5 },
        EditOp::ScaleColumns { layer: 1, target: ColumnTarget::AttnOut, cols: vec![1, 4], scale: 0.75 },
        EditOp::ScaleColumns { layer: 2, target: ColumnTarget::SharedExpert, cols: vec![0, 3], scale: 0.5 },
    ] {
        nh_s.apply(&mut nh_m, &op).unwrap();
    }
    let out_nh = work.join("nh_patched.gguf");
    assert_eq!(save_patched_gguf_cow(&nh_p, &out_nh, &nh_m, &nh_s).unwrap().tensors_patched, 3);
    assert_eq!(exact_logits_bits(&Gguf::open(&out_nh, Device::Cpu).unwrap().load_model().unwrap(), &toks), exact_logits_bits(&nh_m, &toks));
    assert_eq!(err_msg(save_patched_gguf_cow(&nh_p, &work.join("b1.gguf"), &mc, &sess).unwrap_err()), "save_patched_gguf_cow: expected LFM2 general.architecture, got \"nemotron_h_moe\"");
    assert_eq!(err_msg(save_patched_gguf_cow(&lfm_p, &work.join("b2.gguf"), &nh_m, &nh_s).unwrap_err()), "save_patched_gguf_cow: expected Nemotron-H general.architecture, got \"lfm2moe\"");
}

#[test]
fn nh_and_lfm2_fd_slopes_mgs_and_rollback() {
    let _g = TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let work = TmpPath::dir("wsp-nh-fd", "work");
    let (nh_dense_p, nh_lat_p, lfm_p) = (work.join("nh_d.gguf"), work.join("nh_l.gguf"), work.join("lfm.gguf"));
    write_nh_gguf(&nh_dense_p, "MAF", false, false, 0xC301, None);
    write_nh_gguf(&nh_lat_p, "MAE", true, true, 0xC302, None);
    write_lfm2_moe_gguf(&lfm_p, 0xC303);

    let (toks, neg, pos, d, eps) = ([3u32, 11, 5, 19, 7, 23, 13, 2], [1usize, 2, 3], [5usize, 6, 7], 32usize, 1e-3_f32);
    let check_fd_col = |m: &mut LlamaModel, layer: usize, target: ColumnTarget, neg_a: &[f64], pos_a: &[f64], tag: &str| {
        let z0 = m.hidden_states_at_exact(&toks, &[layer]).unwrap().pop().unwrap();
        let d_u = normalize_f64(&contrast_dir_f64(&z0, &neg, &pos, d)).unwrap();
        let top = locate_down_proj_columns(m, layer, target, &d_u, Some(neg_a), Some(pos_a), 4).unwrap()[0];
        let base = dot_f64(&d_u, &contrast_dir_f64(&z0, &neg, &pos, d));
        let mut s = WeightEditSession::new(m).unwrap();
        s.snapshot();
        s.apply(m, &EditOp::ScaleColumns { layer, target, cols: vec![top.col], scale: 1.0 + eps }).unwrap();
        let z1 = m.hidden_states_at_exact(&toks, &[layer]).unwrap().pop().unwrap();
        let fd = (dot_f64(&d_u, &contrast_dir_f64(&z1, &neg, &pos, d)) - base) / f64::from(eps);
        assert!((fd - top.score).abs() / top.score.abs() < 1e-3, "{tag} FD {fd} vs {}", top.score);
        assert!(s.rollback(m).unwrap());
        assert_eq!(m.hidden_states_at_exact(&toks, &[layer]).unwrap()[0].to_bits().unwrap(), z0.to_bits().unwrap());
    };
    let check_fd_head = |m: &mut LlamaModel, layer: usize, tag: &str| {
        let z0 = m.hidden_states_at_exact(&toks, &[layer]).unwrap().pop().unwrap();
        let d_u = normalize_f64(&contrast_dir_f64(&z0, &neg, &pos, d)).unwrap();
        let o_neg = m.attention_o_inputs_at(&toks, &[layer], Some(&neg), 1).unwrap()[0].clone().unwrap();
        let o_pos = m.attention_o_inputs_at(&toks, &[layer], Some(&pos), 1).unwrap()[0].clone().unwrap();
        let top = locate_attention_heads_differential(m, layer, &d_u, &o_neg, &o_pos, 4).unwrap()[0];
        let base = dot_f64(&d_u, &contrast_dir_f64(&z0, &neg, &pos, d));
        let mut s = WeightEditSession::new(m).unwrap();
        s.snapshot();
        s.apply(m, &EditOp::ScaleAttentionHead { layer, head: top.head, scale: 1.0 + eps }).unwrap();
        let z1 = m.hidden_states_at_exact(&toks, &[layer]).unwrap().pop().unwrap();
        let fd = (dot_f64(&d_u, &contrast_dir_f64(&z1, &neg, &pos, d)) - base) / f64::from(eps);
        assert!((fd - top.score).abs() / top.score.abs() < 1e-3, "{tag} head FD {fd} vs {}", top.score);
        assert!(s.rollback(m).unwrap());
    };
    let mean_dense = |m: &LlamaModel, layer: usize, idxs: &[usize]| -> Vec<f64> {
        let MlpActivationKind::Dense { act } = &m.mlp_activations_at(&toks, &[layer], Some(idxs), 1).unwrap()[0].kind else { unreachable!() };
        let (w, vals) = (act.shape()[1], act.to_vec().unwrap());
        let mut acc = vec![0.0_f64; w];
        for r in 0..idxs.len() { for c in 0..w { acc[c] += f64::from(vals[r * w + c]); } }
        for x in &mut acc { *x /= idxs.len() as f64; }
        acc
    };

    let mut nh_d = Gguf::open(&nh_dense_p, Device::Gpu).unwrap().load_model().unwrap();
    let m_neg = mean_attention_o_input_t0(nh_d.attention_o_inputs_at(&toks, &[0], Some(&neg), 1).unwrap()[0].as_ref().unwrap()).unwrap();
    let m_pos = mean_attention_o_input_t0(nh_d.attention_o_inputs_at(&toks, &[0], Some(&pos), 1).unwrap()[0].as_ref().unwrap()).unwrap();
    check_fd_col(&mut nh_d, 0, ColumnTarget::LinearAttnOut, &m_neg, &m_pos, "NH Mamba");
    check_fd_head(&mut nh_d, 1, "NH Attention");
    let (mlp_neg, mlp_pos) = (mean_dense(&nh_d, 2, &neg), mean_dense(&nh_d, 2, &pos));
    check_fd_col(&mut nh_d, 2, ColumnTarget::DenseMlp, &mlp_neg, &mlp_pos, "NH Mlp");

    let mut nh_l = Gguf::open(&nh_lat_p, Device::Gpu).unwrap().load_model().unwrap();
    let sh_neg = mean_shared_expert_act_t0(&nh_l.mlp_activations_at(&toks, &[2], Some(&neg), 1).unwrap()[0]).unwrap();
    let sh_pos = mean_shared_expert_act_t0(&nh_l.mlp_activations_at(&toks, &[2], Some(&pos), 1).unwrap()[0]).unwrap();
    check_fd_col(&mut nh_l, 2, ColumnTarget::SharedExpert, &sh_neg, &sh_pos, "Latent NH SharedExpert");

    // 2-direction MGS protection + ProjectColumns + 0-ULP LIFO rollback.
    let z_lat0 = nh_l.hidden_states_at_exact(&toks, &[2]).unwrap().pop().unwrap();
    let d_prot = normalize_f64(&contrast_dir_f64(&z_lat0, &neg, &pos, d)).unwrap();
    let d_a: Vec<f64> = (0..d).map(|i| if i == 0 { 1.0 } else { -0.25 }).collect();
    let d_b: Vec<f64> = (0..d).map(|i| if i == 1 { 1.0 } else { 0.35 }).collect();
    let mut s_mgs = WeightEditSession::new(&nh_l).unwrap();
    s_mgs.snapshot();
    s_mgs.seed_protected_ffn_direction(2, &d_prot).unwrap();
    let u1 = s_mgs.commit_direction(2, TensorTarget::SharedDown, &d_a).unwrap();
    let u2 = s_mgs.commit_direction(2, TensorTarget::SharedDown, &d_b).unwrap();
    assert!(dot_f64(&u1, &d_prot).abs() < 1e-12 && dot_f64(&u2, &d_prot).abs() < 1e-12 && dot_f64(&u2, &u1).abs() < 1e-12);
    s_mgs.apply(&mut nh_l, &EditOp::ProjectColumns { layer: 2, target: ColumnTarget::SharedExpert, cols: vec![0, 1], dir_f32: u2.iter().map(|&x| x as f32).collect(), alpha: 0.5, norm_preserving: true }).unwrap();
    assert!(s_mgs.rollback(&mut nh_l).unwrap());
    assert_eq!(nh_l.hidden_states_at_exact(&toks, &[2]).unwrap()[0].to_bits().unwrap(), z_lat0.to_bits().unwrap());

    // LFM2-MoE: Conv (0), Ffn(Dense) (1), Attention (2), resident Ffn(Moe) (3, unequal weights, scale=2.25).
    let mut lfm = Gguf::open(&lfm_p, Device::Gpu).unwrap().load_model().unwrap();
    let c_neg = mean_attention_o_input_t0(lfm.attention_o_inputs_at(&toks, &[0], Some(&neg), 1).unwrap()[0].as_ref().unwrap()).unwrap();
    let c_pos = mean_attention_o_input_t0(lfm.attention_o_inputs_at(&toks, &[0], Some(&pos), 1).unwrap()[0].as_ref().unwrap()).unwrap();
    check_fd_col(&mut lfm, 0, ColumnTarget::LinearAttnOut, &c_neg, &c_pos, "LFM2 Conv");
    let (fd_neg, fd_pos) = (mean_dense(&lfm, 1, &neg), mean_dense(&lfm, 1, &pos));
    check_fd_col(&mut lfm, 1, ColumnTarget::DenseMlp, &fd_neg, &fd_pos, "LFM2 Ffn(Dense)");
    check_fd_head(&mut lfm, 2, "LFM2 Attention");

    let z_moe0 = lfm.hidden_states_at_exact(&toks, &[3]).unwrap().pop().unwrap();
    let d_moe = normalize_f64(&contrast_dir_f64(&z_moe0, &neg, &pos, d)).unwrap();
    let tap_neg = lfm.mlp_activations_at(&toks, &[3], Some(&neg), 1).unwrap().pop().unwrap();
    let tap_pos = lfm.mlp_activations_at(&toks, &[3], Some(&pos), 1).unwrap().pop().unwrap();
    if let MlpActivationKind::Moe { weights, .. } = &tap_neg.kind {
        let wv = weights.to_vec().unwrap();
        assert!((wv[0] - wv[1]).abs() > 1e-3 && (wv[0] + wv[1] - 2.25).abs() < 1e-4);
    }
    let top_e = locate_moe_expert_columns(&lfm, 3, ExpertTarget::MoeDown, &d_moe, &tap_neg, &tap_pos, 4).unwrap()[0];
    let (e_idx, base_moe) = (top_e.expert.unwrap(), dot_f64(&d_moe, &contrast_dir_f64(&z_moe0, &neg, &pos, d)));
    let mut s_moe = WeightEditSession::new(&lfm).unwrap();
    s_moe.set_allow_routed_experts(true);
    s_moe.snapshot();
    s_moe.apply(&mut lfm, &EditOp::ScaleExpertColumns { layer: 3, target: ExpertTarget::MoeDown, expert: e_idx, cols: vec![top_e.col], scale: 1.0 + eps }).unwrap();
    let fd_moe = (dot_f64(&d_moe, &contrast_dir_f64(&lfm.hidden_states_at_exact(&toks, &[3]).unwrap().pop().unwrap(), &neg, &pos, d)) - base_moe) / f64::from(eps);
    assert!((fd_moe - top_e.score).abs() / top_e.score.abs() < 1e-3, "LFM2 MoE FD {fd_moe} vs {}", top_e.score);
    s_moe.apply(&mut lfm, &EditOp::ProjectExpertColumns { layer: 3, target: ExpertTarget::MoeDown, expert: e_idx, cols: vec![top_e.col], dir_f32: d_moe.iter().map(|&x| x as f32).collect(), alpha: 0.5, norm_preserving: true }).unwrap();
    assert!(s_moe.rollback(&mut lfm).unwrap());
    assert_eq!(lfm.hidden_states_at_exact(&toks, &[3]).unwrap()[0].to_bits().unwrap(), z_moe0.to_bits().unwrap());
    assert_eq!(err_msg(locate_attention_heads(&lfm, 0, &d_moe, &[1.0; 4], &[0.5; 4], 2).unwrap_err()), "layer 0 is NhMixer::Conv (no AttnOut o_proj)");
}

#[test]
fn nh_frozen_denylist_cov_and_state_guards() {
    let _g = TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let work = TmpPath::dir("wsp-nh-guards", "work");

    for name in [
        "blk.0.ssm_d", "blk.0.ssm_in.weight", "blk.0.ssm_norm.weight", "blk.0.ssm_a", "blk.0.ssm_dt.bias",
        "blk.0.ssm_conv1d.weight", "blk.0.ssm_conv1d.bias", "blk.0.shortconv.conv.weight",
        "blk.0.shortconv.in_proj.weight", "model.layers.0.conv.conv.weight",
        "model.layers.0.conv.in_proj.weight", "backbone.layers.0.mixer.D",
        "backbone.layers.0.mixer.A_log", "backbone.layers.0.mamba.D",
    ] {
        assert_eq!(classify_edit_target(name), SafeTargetClass::RefusedRecurrentDecayOrConv, "{name}");
        assert_eq!(err_msg(check_safe_target_name(name, false).unwrap_err()), safe_err(name));
        assert_eq!(err_msg(check_safe_target_name(name, true).unwrap_err()), safe_err(name));
    }
    for name in [
        "blk.2.ffn_latent_down.weight", "blk.2.ffn_latent_up.weight",
        "backbone.layers.2.mixer.fc1_latent_proj.weight", "backbone.layers.2.mixer.fc2_latent_proj.weight",
    ] {
        assert_eq!(classify_edit_target(name), SafeTargetClass::RefusedMlaOrDsaBottleneck, "{name}");
        assert_eq!(err_msg(check_safe_target_name(name, false).unwrap_err()), safe_err(name));
        assert_eq!(err_msg(check_safe_target_name(name, true).unwrap_err()), safe_err(name));
    }
    for safe in [
        "backbone.layers.1.mixer.o_proj.weight", "backbone.layers.2.mixer.down_proj.weight",
        "model.layers.0.feed_forward.w2.weight", "backbone.layers.2.mixer.shared_experts.down_proj.weight",
        "model.layers.0.conv.out_proj.weight", "blk.0.shortconv.out_proj.weight",
        "blk.0.ssm_out.weight", "backbone.layers.0.mixer.out_proj.weight",
    ] {
        check_safe_target_name(safe, false).unwrap();
    }

    let (nh_dense_p, nh_moe_p, lfm_p) = (work.join("nh_d.gguf"), work.join("nh_e.gguf"), work.join("lfm.gguf"));
    write_nh_gguf(&nh_dense_p, "MAF", false, false, 0xD401, None);
    write_nh_gguf(&nh_moe_p, "MAE", true, false, 0xD402, None);
    write_lfm2_moe_gguf(&lfm_p, 0xD403);
    let nh_d = attach_w0_identity(&work, "nhd", Gguf::open(&nh_dense_p, Device::Cpu).unwrap().load_model().unwrap());
    let mut nh_e = attach_w0_identity(&work, "nhe", Gguf::open(&nh_moe_p, Device::Cpu).unwrap().load_model().unwrap());
    let mut lfm = attach_w0_identity(&work, "lfm", Gguf::open(&lfm_p, Device::Cpu).unwrap().load_model().unwrap());
    let toks = [1u32, 4, 7, 10, 13, 16];

    assert_eq!(err_msg(build_cov_cache(&nh_d, &toks, None, &work.join("bm.cov"), &[], &CovBuildConfig { target_mode: CovTargetMode::Auto, layers: Some(vec![0]), skip_preflight: true, ..Default::default() }).unwrap_err()), "wsp build-cov: layer 0 is Mamba (no MLP/MoE sublayer)");
    assert_eq!(err_msg(build_cov_cache(&nh_e, &toks, None, &work.join("be.cov"), &[], &CovBuildConfig { target_mode: CovTargetMode::Auto, layers: None, skip_preflight: true, ..Default::default() }).unwrap_err()), "wsp build-cov: no matching FFN layers in model");
    assert_eq!(err_msg(build_cov_cache(&nh_e, &toks, None, &work.join("bem.cov"), &[], &CovBuildConfig { target_mode: CovTargetMode::Auto, layers: Some(vec![2]), skip_preflight: true, ..Default::default() }).unwrap_err()), NH_ROUTED_ERR);
    assert_eq!(build_cov_cache(&nh_d, &toks, None, &work.join("ok_nh.cov"), &[], &CovBuildConfig { target_mode: CovTargetMode::Auto, layers: None, skip_preflight: true, ..Default::default() }).unwrap().header.entries.len(), 1);
    assert_eq!(build_cov_cache(&lfm, &toks, None, &work.join("ok_lfm.cov"), &[], &CovBuildConfig { target_mode: CovTargetMode::Auto, layers: None, skip_preflight: true, ..Default::default() }).unwrap().header.entries.len(), 5);

    // state.rs `num_experts_at_layer`: LFM2-MoE accepts `ExpertDown`, Nemotron-H MoE refuses it.
    let mut sess = WeightEditSession::new(&lfm).unwrap();
    sess.set_allow_routed_experts(true);
    let _ = sess.commit_direction(3, TensorTarget::ExpertDown(3), &normalize_f64(&vec![1.0_f64; 32]).unwrap()).unwrap();
    let state_p = work.join("lfm_state.json");
    sess.save_state(&lfm, &state_p).unwrap();
    assert_eq!(WeightEditSession::load_state_with_routed_experts(&mut lfm, &state_p, true).unwrap().edit_count(), 0);

    let mut nh_sess = WeightEditSession::new(&nh_e).unwrap();
    let _ = nh_sess.commit_direction(2, TensorTarget::ExpertDown(0), &normalize_f64(&vec![1.0_f64; 32]).unwrap()).unwrap();
    let nh_state_p = work.join("nh_state.json");
    nh_sess.save_state(&nh_e, &nh_state_p).unwrap();
    assert!(WeightEditSession::load_state_with_routed_experts(&mut nh_e, &nh_state_p, true).is_err());
}
