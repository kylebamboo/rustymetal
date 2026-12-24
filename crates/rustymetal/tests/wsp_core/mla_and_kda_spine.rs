#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Deterministic CPU/GPU `0-ULP` + LIFO rollback + frozen-target refusal + SafeTensors/CoW GGUF
//! export tests for `wsp-mla-and-kda-spine` (`DeepSeek2`, `GLM-5`/`GLM-5.3`, and `KimiLinear`).

use crate::mla_and_kda_fixtures as fx;
use crate::tmp_path::TmpPath;
use crate::{TELEMETRY_LOCK, err_msg};
use fx::{
    build_deepseek2_gguf, build_glm5next_gguf, build_kimi_linear_gguf, exact_logits_bits,
    ffn_down_bits, lin_bits, lin_mapped, moe_exps_bits, write_stub_safetensors_dir,
};
use rustymetal::finetune::{PatchOpts, save_patched_safetensors};
use rustymetal::gguf::Gguf;
use rustymetal::glm5::loop_core::Glm5LoopConfig;
use rustymetal::glm5::model::Glm5Mixer;
use rustymetal::nn::{FeedForward, Linear};
use rustymetal::steer::{MlpActivationKind, PositionTarget, ResidualSteer, SteerOp};
use rustymetal::wsp::edit_bundle::{SafeTargetClass, classify_edit_target};
use rustymetal::wsp::ops::check_safe_target_name;
use rustymetal::wsp::report::{collect_patched_tensors, replay_edits_json};
use rustymetal::wsp::{
    ColumnTarget, EditOp, ExpertTarget, TensorTarget, WeightEditSession, check_wsp_supported,
    detach_mapped_float_wsp_targets, locate_attention_heads, locate_attention_heads_differential,
    locate_down_proj_columns, locate_moe_expert_columns, save_patched_gguf_cow,
};
use rustymetal::{Array, Device, Error, ExecMode, safetensors};

const MAPPED_REFUSAL: &str =
    "WSP in-place edit refused: weight Storage is file-mapped (call detach_mapped_float_wsp_targets before WeightEditSession::new)";
const GLM5_MHC_DIRECTIONAL_REFUSAL: &str =
    "wsp: residual-direction edits, locators, AddRank1, and MGS are not supported on GLM-5 mHC multi-stream layers (token-dependent H_post pullback)";

fn safe_err(name: &str) -> String {
    format!("wsp: target {name} is frozen by default safe-target policy (decay/conv, MLA/DSA, mHC, or routed expert)")
}

#[test]
fn deepseek2_decoder_prefix_and_spine_probe_edit_rollback_and_exports_0ulp() {
    let _g = TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let work = TmpPath::dir("wsp-mla-ds2", "work");
    let gguf_path = work.join("ds2.gguf");
    std::fs::write(&gguf_path, build_deepseek2_gguf(0xD502)).unwrap();

    let mut mg = Gguf::open(&gguf_path, Device::Gpu).unwrap().load_model().unwrap();
    let mut mc = Gguf::open(&gguf_path, Device::Cpu).unwrap().load_model().unwrap();
    let mut mc2 = Gguf::open(&gguf_path, Device::Cpu).unwrap().load_model().unwrap();

    // 1. Fixed trailing dot in `gguf/deepseek2.rs:457` (verified via edits_json & collect_patched_tensors).
    check_wsp_supported(&mg).unwrap();

    // 2. Exact-tier T2 probes: 0-ULP GPU == CPU (and independent of ExecMode::Fast).
    let toks = [3u32, 11, 5, 19, 7];
    let qpos = [1usize, 3];
    mg.exec_mode = ExecMode::Fast;
    let aw_g = mg.attention_weights_at(&toks, &[0, 1], &qpos, 1).unwrap();
    let aw_c = mc.attention_weights_at(&toks, &[0, 1], &qpos, 1).unwrap();
    let ao_g = mg.attention_o_inputs_at(&toks, &[0, 1], Some(&qpos), 1).unwrap();
    let ao_c = mc.attention_o_inputs_at(&toks, &[0, 1], Some(&qpos), 1).unwrap();
    let mlp_g = mg.mlp_activations_at(&toks, &[0, 1], Some(&qpos), 1).unwrap();
    let mlp_c = mc.mlp_activations_at(&toks, &[0, 1], Some(&qpos), 1).unwrap();
    mg.exec_mode = ExecMode::Exact;

    for l in 0..2 {
        assert_eq!(aw_g[l].as_ref().unwrap().weights.to_bits().unwrap(), aw_c[l].as_ref().unwrap().weights.to_bits().unwrap());
        let og = ao_g[l].as_ref().unwrap();
        let oc = ao_c[l].as_ref().unwrap();
        assert_eq!((og.num_heads, og.head_dim), (4, 8));
        assert_eq!(og.o_input.shape(), &[2, 32]);
        assert_eq!(og.o_input.to_bits().unwrap(), oc.o_input.to_bits().unwrap());
    }
    match (&mlp_g[0].kind, &mlp_c[0].kind) {
        (MlpActivationKind::Dense { act: g }, MlpActivationKind::Dense { act: c }) => assert_eq!(g.to_bits().unwrap(), c.to_bits().unwrap()),
        _ => panic!("expected Dense tap at layer 0"),
    }
    match (&mlp_g[1].kind, &mlp_c[1].kind) {
        (
            MlpActivationKind::Moe { idx: ig, weights: wg, expert_act: ag, shared_act: Some(sg), .. },
            MlpActivationKind::Moe { idx: ic, weights: wc, expert_act: ac, shared_act: Some(sc), .. },
        ) => {
            assert_eq!(ig.to_bits().unwrap(), ic.to_bits().unwrap());
            assert_eq!(wg.to_bits().unwrap(), wc.to_bits().unwrap());
            assert_eq!(ag.to_bits().unwrap(), ac.to_bits().unwrap());
            assert_eq!(sg.to_bits().unwrap(), sc.to_bits().unwrap());
        }
        _ => panic!("expected Moe+SharedExpert tap at layer 1"),
    }

    // 3. Universal mapped-storage refusal before detach, then 0-ULP detach leaving frozen MLA mapped.
    //    `gguf/deepseek2.rs` detaches float tensors at load, so bind real `StorageKind::Mapped`
    //    views from `Gguf::array` onto spine + frozen weights to exercise the mapped-checkpoint path.
    let ds_gg = Gguf::open(&gguf_path, Device::Cpu).unwrap();
    {
        let ds_m = mc.deepseek2.as_mut().unwrap();
        ds_m.layers[0].o_proj = Linear::Dense { w: ds_gg.array("blk.0.attn_output.weight").unwrap(), bias: None };
        ds_m.layers[0].kv_a = Linear::Dense { w: ds_gg.array("blk.0.attn_kv_a_mqa.weight").unwrap(), bias: None };
        if let FeedForward::Dense(m0) = &mut ds_m.layers[0].mlp {
            m0.down = Linear::Dense { w: ds_gg.array("blk.0.ffn_down.weight").unwrap(), bias: None };
        }
        if let FeedForward::Moe(m1) = &mut ds_m.layers[1].mlp {
            m1.down = rustymetal::moe::Experts::Dense { w: ds_gg.array("blk.1.ffn_down_exps.weight").unwrap() };
            m1.shared.as_mut().unwrap().mlp.down =
                Linear::Dense { w: ds_gg.array("blk.1.ffn_down_shexp.weight").unwrap(), bias: None };
        }
    }
    let ds_c = mc.deepseek2.as_ref().unwrap();
    assert!(lin_mapped(&ds_c.layers[0].o_proj));
    assert!(lin_mapped(&ds_c.layers[0].kv_a));
    let orig_o0 = lin_bits(&ds_c.layers[0].o_proj);
    let orig_d0 = ffn_down_bits(&ds_c.layers[0].mlp);
    let orig_sh1 = ffn_down_bits(&ds_c.layers[1].mlp);
    let orig_kva0 = lin_bits(&ds_c.layers[0].kv_a);
    let orig_qa0 = match &ds_c.layers[0].q_proj { rustymetal::deepseek2::MlaQueryProj::LowRank { q_a, .. } => lin_bits(q_a), _ => unreachable!() };
    let orig_logits_c = exact_logits_bits(&mc, &toks);
    assert_eq!(exact_logits_bits(&mg, &toks), orig_logits_c);

    let mut pre_sess = WeightEditSession::new(&mc).unwrap();
    let mapped_err = pre_sess.apply(&mut mc, &EditOp::ScaleColumns { layer: 0, target: ColumnTarget::AttnOut, cols: vec![0], scale: 0.5 }).unwrap_err();
    assert_eq!(err_msg(mapped_err), MAPPED_REFUSAL);
    drop(pre_sess);

    assert_eq!(detach_mapped_float_wsp_targets(&mut mc).unwrap(), 4);
    assert_eq!(detach_mapped_float_wsp_targets(&mut mg).unwrap(), 0);
    assert!(!lin_mapped(&mc.deepseek2.as_ref().unwrap().layers[0].o_proj));
    assert!(lin_mapped(&mc.deepseek2.as_ref().unwrap().layers[0].kv_a), "frozen kv_a must remain untouched/mapped");
    assert_eq!(lin_bits(&mc.deepseek2.as_ref().unwrap().layers[0].o_proj), orig_o0);
    assert_eq!(ffn_down_bits(&mc.deepseek2.as_ref().unwrap().layers[0].mlp), orig_d0);
    assert_eq!(ffn_down_bits(&mc.deepseek2.as_ref().unwrap().layers[1].mlp), orig_sh1);

    // 4. Default-frozen routed experts, cross-model fingerprint mismatch, LIFO rollback 0-ULP.
    let mut sess = WeightEditSession::new(&mc).unwrap();
    let routed_err = sess.apply(&mut mc, &EditOp::ScaleExpertColumns { layer: 1, target: ExpertTarget::MoeDown, expert: 0, cols: vec![0], scale: 0.5 }).unwrap_err();
    assert_eq!(err_msg(routed_err), safe_err("layer.1.moe_down.expert.0"));
    let fp_err = sess.apply(&mut mc2, &EditOp::ScaleColumns { layer: 0, target: ColumnTarget::AttnOut, cols: vec![0], scale: 0.5 }).unwrap_err();
    assert!(err_msg(fp_err).contains("fingerprint mismatch"));
    assert!(matches!(sess.apply(&mut mc, &EditOp::ScaleColumns { layer: 0, target: ColumnTarget::LinearAttnOut, cols: vec![0], scale: 0.5 }), Err(Error::Unsupported(_))));

    sess.snapshot();
    let dir: Vec<f32> = (0..32).map(|i| if i == 0 { 1.0 } else { 0.0 }).collect();
    sess.apply(&mut mc, &EditOp::ProjectColumns { layer: 0, target: ColumnTarget::AttnOut, cols: vec![0, 3], dir_f32: dir, alpha: 0.5, norm_preserving: false }).unwrap();
    sess.apply(&mut mc, &EditOp::ScaleAttentionHead { layer: 0, head: 1, scale: 0.75 }).unwrap();
    sess.apply(&mut mc, &EditOp::ScaleColumns { layer: 0, target: ColumnTarget::DenseMlp, cols: vec![1, 2], scale: 0.5 }).unwrap();
    sess.apply(&mut mc, &EditOp::AddLowRank { layer: 1, target: ColumnTarget::SharedExpert, cols: Some(vec![0, 4]), rank: 1, u_f64: vec![0.1; 32], v_f64: vec![0.2, -0.3] }).unwrap();
    assert_ne!(lin_bits(&mc.deepseek2.as_ref().unwrap().layers[0].o_proj), orig_o0);
    assert_ne!(exact_logits_bits(&mc, &toks), orig_logits_c);

    assert!(sess.rollback(&mut mc).unwrap());
    assert_eq!(lin_bits(&mc.deepseek2.as_ref().unwrap().layers[0].o_proj), orig_o0);
    assert_eq!(ffn_down_bits(&mc.deepseek2.as_ref().unwrap().layers[0].mlp), orig_d0);
    assert_eq!(ffn_down_bits(&mc.deepseek2.as_ref().unwrap().layers[1].mlp), orig_sh1);
    assert_eq!(exact_logits_bits(&mc, &toks), orig_logits_c);

    // 5. Opt-in routed expert edit + rollback, then commit spine edits + CoW GGUF & SafeTensors export.
    sess.set_allow_routed_experts(true);
    let orig_e1 = moe_exps_bits(&mc.deepseek2.as_ref().unwrap().layers[1].mlp);
    sess.snapshot();
    sess.apply(&mut mc, &EditOp::ScaleExpertColumns { layer: 1, target: ExpertTarget::MoeDown, expert: 0, cols: vec![0], scale: 0.25 }).unwrap();
    assert_ne!(moe_exps_bits(&mc.deepseek2.as_ref().unwrap().layers[1].mlp), orig_e1);
    assert!(sess.rollback(&mut mc).unwrap());
    assert_eq!(moe_exps_bits(&mc.deepseek2.as_ref().unwrap().layers[1].mlp), orig_e1);
    sess.set_allow_routed_experts(false);

    for op in [
        EditOp::ScaleColumns { layer: 0, target: ColumnTarget::AttnOut, cols: vec![0, 2], scale: 0.5 },
        EditOp::ScaleColumns { layer: 0, target: ColumnTarget::DenseMlp, cols: vec![1], scale: 0.75 },
        EditOp::ScaleColumns { layer: 1, target: ColumnTarget::SharedExpert, cols: vec![0, 3], scale: 0.5 },
    ] {
        sess.apply(&mut mc, &op).unwrap();
    }
    let edited_logits = exact_logits_bits(&mc, &toks);
    assert_eq!(lin_bits(&mc.deepseek2.as_ref().unwrap().layers[0].kv_a), orig_kva0);
    let cur_qa0 = match &mc.deepseek2.as_ref().unwrap().layers[0].q_proj { rustymetal::deepseek2::MlaQueryProj::LowRank { q_a, .. } => lin_bits(q_a), _ => unreachable!() };
    assert_eq!(cur_qa0, orig_qa0);

    let out_gguf = work.join("ds2_patched.gguf");
    assert_eq!(save_patched_gguf_cow(&gguf_path, &out_gguf, &mc, &sess).unwrap().tensors_patched, 3);
    let reloaded = Gguf::open(&out_gguf, Device::Cpu).unwrap().load_model().unwrap();
    assert_eq!(lin_bits(&reloaded.deepseek2.as_ref().unwrap().layers[0].o_proj), lin_bits(&mc.deepseek2.as_ref().unwrap().layers[0].o_proj));
    assert_eq!(ffn_down_bits(&reloaded.deepseek2.as_ref().unwrap().layers[0].mlp), ffn_down_bits(&mc.deepseek2.as_ref().unwrap().layers[0].mlp));
    assert_eq!(ffn_down_bits(&reloaded.deepseek2.as_ref().unwrap().layers[1].mlp), ffn_down_bits(&mc.deepseek2.as_ref().unwrap().layers[1].mlp));
    assert_eq!(exact_logits_bits(&reloaded, &toks), edited_logits);

    let st_src = work.join("st_src");
    let ds2_orig = mc2.deepseek2.as_ref().unwrap();
    let (Linear::Dense { w: o0_w, .. }, FeedForward::Dense(m0), FeedForward::Moe(m1)) =
        (&ds2_orig.layers[0].o_proj, &ds2_orig.layers[0].mlp, &ds2_orig.layers[1].mlp) else { unreachable!() };
    let (Linear::Dense { w: d0_w, .. }, Linear::Dense { w: sh1_w, .. }) =
        (&m0.down, &m1.shared.as_ref().unwrap().mlp.down) else { unreachable!() };
    write_stub_safetensors_dir(&st_src, &[
        ("model.layers.0.self_attn.o_proj.weight", o0_w),
        ("model.layers.0.mlp.down_proj.weight", d0_w),
        ("model.layers.1.mlp.shared_experts.down_proj.weight", sh1_w),
    ]);
    let patches = collect_patched_tensors(&mc, &st_src, &sess).unwrap();
    let pnames: Vec<&str> = patches.iter().map(|p| p.name.as_str()).collect();
    assert_eq!(pnames, vec![
        "model.layers.0.self_attn.o_proj.weight",
        "model.layers.0.mlp.down_proj.weight",
        "model.layers.1.mlp.shared_experts.down_proj.weight",
    ]);
    let edits_text = sess.edits_json();
    assert!(edits_text.contains("\"model.layers.0.self_attn.o_proj.weight\""), "expected trailing dot decoder_prefix in edits.json: {edits_text}");
    assert!(!edits_text.contains("\"modellayers."), "missing trailing dot in decoder_prefix: {edits_text}");
    let st_out = work.join("st_out");
    save_patched_safetensors(&st_src, &st_out, &patches, &PatchOpts::default()).unwrap();
    let exported = safetensors::SafeTensors::open(st_out.join("model.safetensors"), Device::Cpu).unwrap();
    assert_eq!(exported.get("model.layers.0.self_attn.o_proj.weight").unwrap().to_bits().unwrap(), lin_bits(&mc.deepseek2.as_ref().unwrap().layers[0].o_proj));
    assert_eq!(exported.get("model.layers.1.mlp.shared_experts.down_proj.weight").unwrap().to_bits().unwrap(), ffn_down_bits(&mc.deepseek2.as_ref().unwrap().layers[1].mlp));

    let _g_sess = replay_edits_json(&mut mg, Some(&st_src), &edits_text).unwrap();
    assert_eq!(exact_logits_bits(&mg, &toks), edited_logits);
}

#[test]
fn glm5_kda_dsa_mhc_spine_probe_edit_rollback_and_exports_0ulp() {
    let _g = TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let work = TmpPath::dir("wsp-kda-glm5", "work");
    let gguf_kda = work.join("glm5_kda_out.gguf");
    let gguf_ssm = work.join("glm5_ssm_out.gguf");
    std::fs::write(&gguf_kda, build_glm5next_gguf(0x6153, "kda_out.weight")).unwrap();
    std::fs::write(&gguf_ssm, build_glm5next_gguf(0x6154, "ssm_out.weight")).unwrap();

    let mut mg = Gguf::open(&gguf_kda, Device::Gpu).unwrap().load_model().unwrap();
    let mut mc = Gguf::open(&gguf_kda, Device::Cpu).unwrap().load_model().unwrap();
    check_wsp_supported(&mg).unwrap();

    // 1. Exact-tier T2 probes across 3 KDA + 1 DSA(KPool indexer) + 4-stream mHC: 0-ULP GPU == CPU.
    let toks = [2u32, 9, 14, 6, 21];
    let qpos = [1usize, 4];
    mg.exec_mode = ExecMode::Fast;
    let ao_g = mg.attention_o_inputs_at(&toks, &[0, 2, 3], Some(&qpos), 1).unwrap();
    let ao_c = mc.attention_o_inputs_at(&toks, &[0, 2, 3], Some(&qpos), 1).unwrap();
    let mlp_g = mg.mlp_activations_at(&toks, &[0, 3], Some(&qpos), 1).unwrap();
    let mlp_c = mc.mlp_activations_at(&toks, &[0, 3], Some(&qpos), 1).unwrap();
    let aw_kda = mg.attention_weights_at(&toks, &[0, 2], &qpos, 1).unwrap();
    assert!(aw_kda.iter().all(Option::is_none));
    assert!(matches!(mg.attention_weights_at(&toks, &[3], &qpos, 1), Err(Error::Unsupported(_))));
    mg.exec_mode = ExecMode::Exact;

    for idx in 0..3 {
        assert_eq!(ao_g[idx].as_ref().unwrap().o_input.to_bits().unwrap(), ao_c[idx].as_ref().unwrap().o_input.to_bits().unwrap());
    }
    assert_eq!(ao_c[0].as_ref().unwrap().o_input.shape(), &[2, 32]);
    assert_eq!(ao_c[2].as_ref().unwrap().o_input.shape(), &[2, 32]);
    match (&mlp_g[0].kind, &mlp_c[0].kind) {
        (MlpActivationKind::Dense { act: g }, MlpActivationKind::Dense { act: c }) => assert_eq!(g.to_bits().unwrap(), c.to_bits().unwrap()),
        _ => panic!("expected Dense tap at GLM-5 layer 0"),
    }
    match (&mlp_g[1].kind, &mlp_c[1].kind) {
        (MlpActivationKind::Moe { shared_act: Some(sg), .. }, MlpActivationKind::Moe { shared_act: Some(sc), .. }) => {
            assert_eq!(sg.to_bits().unwrap(), sc.to_bits().unwrap());
        }
        _ => panic!("expected Moe+SharedExpert tap at GLM-5 layer 3"),
    }

    // 2. Universal mapped-storage refusal before detach, frozen mHC/KDA/DSA untouched.
    let g5_gg = Gguf::open(&gguf_kda, Device::Cpu).unwrap();
    {
        let g5_m = mc.glm5.as_mut().unwrap();
        if let Glm5Mixer::Kda(k) = &mut g5_m.layers[0].mixer {
            k.o_proj = Linear::Dense { w: g5_gg.array("blk.0.kda_out.weight").unwrap(), bias: None };
            k.a_log = g5_gg.array("blk.0.kda_a_log").unwrap();
        }
        if let FeedForward::Dense(m0) = &mut g5_m.layers[0].mlp {
            m0.down = Linear::Dense { w: g5_gg.array("blk.0.ffn_down.weight").unwrap(), bias: None };
        }
        if let Glm5Mixer::Dsa(d) = &mut g5_m.layers[3].mixer {
            d.o_proj = Linear::Dense { w: g5_gg.array("blk.3.attn_output.weight").unwrap(), bias: None };
            d.kv_a = Linear::Dense { w: g5_gg.array("blk.3.attn_kv_a_mqa.weight").unwrap(), bias: None };
        }
        if let FeedForward::Moe(m3) = &mut g5_m.layers[3].mlp {
            m3.shared.as_mut().unwrap().mlp.down =
                Linear::Dense { w: g5_gg.array("blk.3.ffn_down_shexp.weight").unwrap(), bias: None };
        }
    }
    let g5 = mc.glm5.as_ref().unwrap();
    let kda0_orig = match &g5.layers[0].mixer { Glm5Mixer::Kda(k) => { assert!(lin_mapped(&k.o_proj)); assert!(k.a_log.is_mapped_weight()); lin_bits(&k.o_proj) } _ => unreachable!() };
    let dsa3_orig = match &g5.layers[3].mixer { Glm5Mixer::Dsa(d) => { assert!(lin_mapped(&d.o_proj)); assert!(lin_mapped(&d.kv_a)); lin_bits(&d.o_proj) } _ => unreachable!() };
    let sh3_orig = ffn_down_bits(&g5.layers[3].mlp);
    let mhc_res0_orig = g5.layers[0].attn_mhc.as_ref().unwrap().b_res.to_bits().unwrap();
    let alog0_orig = match &g5.layers[0].mixer { Glm5Mixer::Kda(k) => k.a_log.to_bits().unwrap(), _ => unreachable!() };
    let orig_logits = exact_logits_bits(&mc, &toks);
    assert_eq!(exact_logits_bits(&mg, &toks), orig_logits);

    let mut pre = WeightEditSession::new(&mc).unwrap();
    assert_eq!(err_msg(pre.apply(&mut mc, &EditOp::ScaleColumns { layer: 0, target: ColumnTarget::LinearAttnOut, cols: vec![0], scale: 0.5 }).unwrap_err()), MAPPED_REFUSAL);
    drop(pre);

    assert_eq!(detach_mapped_float_wsp_targets(&mut mc).unwrap(), 4);
    assert_eq!(detach_mapped_float_wsp_targets(&mut mg).unwrap(), 0);
    if let Glm5Mixer::Kda(k) = &mc.glm5.as_ref().unwrap().layers[0].mixer {
        assert!(!lin_mapped(&k.o_proj));
        assert!(k.a_log.is_mapped_weight(), "frozen KDA a_log must remain untouched/mapped");
    }
    if let Glm5Mixer::Dsa(d) = &mc.glm5.as_ref().unwrap().layers[3].mixer {
        assert!(!lin_mapped(&d.o_proj));
        assert!(lin_mapped(&d.kv_a), "frozen DSA kv_a must remain untouched/mapped");
    }

    // 3. Cross-mixer refusals + LIFO rollback 0-ULP.
    let mut sess = WeightEditSession::new(&mc).unwrap();
    assert!(matches!(sess.apply(&mut mc, &EditOp::ScaleColumns { layer: 0, target: ColumnTarget::AttnOut, cols: vec![0], scale: 0.5 }), Err(Error::Unsupported(_))));
    assert!(matches!(sess.apply(&mut mc, &EditOp::ScaleAttentionHead { layer: 0, head: 0, scale: 0.5 }), Err(Error::Unsupported(_))));
    assert!(matches!(sess.apply(&mut mc, &EditOp::ScaleColumns { layer: 3, target: ColumnTarget::LinearAttnOut, cols: vec![0], scale: 0.5 }), Err(Error::Unsupported(_))));
    assert_eq!(
        err_msg(sess.apply(&mut mc, &EditOp::ScaleExpertColumns { layer: 3, target: ExpertTarget::MoeDown, expert: 0, cols: vec![0], scale: 0.5 }).unwrap_err()),
        safe_err("layer.3.moe_down.expert.0")
    );

    sess.snapshot();
    sess.apply(&mut mc, &EditOp::ScaleColumns { layer: 0, target: ColumnTarget::LinearAttnOut, cols: vec![0, 5], scale: 0.5 }).unwrap();
    sess.apply(&mut mc, &EditOp::ScaleColumns { layer: 0, target: ColumnTarget::DenseMlp, cols: vec![2], scale: 0.5 }).unwrap();
    sess.apply(&mut mc, &EditOp::ScaleAttentionHead { layer: 3, head: 2, scale: 0.5 }).unwrap();
    sess.apply(&mut mc, &EditOp::ScaleColumns { layer: 3, target: ColumnTarget::SharedExpert, cols: vec![1, 3], scale: 0.75 }).unwrap();
    assert_ne!(exact_logits_bits(&mc, &toks), orig_logits);
    assert!(sess.rollback(&mut mc).unwrap());
    assert_eq!(exact_logits_bits(&mc, &toks), orig_logits);
    assert_eq!(match &mc.glm5.as_ref().unwrap().layers[0].mixer { Glm5Mixer::Kda(k) => lin_bits(&k.o_proj), _ => unreachable!() }, kda0_orig);
    assert_eq!(match &mc.glm5.as_ref().unwrap().layers[3].mixer { Glm5Mixer::Dsa(d) => lin_bits(&d.o_proj), _ => unreachable!() }, dsa3_orig);
    assert_eq!(ffn_down_bits(&mc.glm5.as_ref().unwrap().layers[3].mlp), sh3_orig);

    // 4. Commit edits & verify CoW GGUF export on `kda_out.weight` AND `ssm_out.weight` + SafeTensors export.
    for op in [
        EditOp::ScaleColumns { layer: 0, target: ColumnTarget::LinearAttnOut, cols: vec![0, 1], scale: 0.5 },
        EditOp::ScaleColumns { layer: 3, target: ColumnTarget::AttnOut, cols: vec![0, 4], scale: 0.5 },
        EditOp::ScaleColumns { layer: 3, target: ColumnTarget::SharedExpert, cols: vec![0], scale: 0.75 },
    ] {
        sess.apply(&mut mc, &op).unwrap();
    }
    let edited_logits = exact_logits_bits(&mc, &toks);
    assert_eq!(mc.glm5.as_ref().unwrap().layers[0].attn_mhc.as_ref().unwrap().b_res.to_bits().unwrap(), mhc_res0_orig);
    assert_eq!(match &mc.glm5.as_ref().unwrap().layers[0].mixer { Glm5Mixer::Kda(k) => k.a_log.to_bits().unwrap(), _ => unreachable!() }, alog0_orig);

    let out_kda = work.join("glm5_kda_patched.gguf");
    assert_eq!(save_patched_gguf_cow(&gguf_kda, &out_kda, &mc, &sess).unwrap().tensors_patched, 3);
    let rel_kda = Gguf::open(&out_kda, Device::Cpu).unwrap().load_model().unwrap();
    assert_eq!(exact_logits_bits(&rel_kda, &toks), edited_logits);

    let mut m_ssm = Gguf::open(&gguf_ssm, Device::Cpu).unwrap().load_model().unwrap();
    detach_mapped_float_wsp_targets(&mut m_ssm).unwrap();
    let mut s_ssm = WeightEditSession::new(&m_ssm).unwrap();
    s_ssm.apply(&mut m_ssm, &EditOp::ScaleColumns { layer: 0, target: ColumnTarget::LinearAttnOut, cols: vec![1, 2], scale: 0.5 }).unwrap();
    let out_ssm = work.join("glm5_ssm_patched.gguf");
    assert_eq!(save_patched_gguf_cow(&gguf_ssm, &out_ssm, &m_ssm, &s_ssm).unwrap().tensors_patched, 1);
    let rel_ssm = Gguf::open(&out_ssm, Device::Cpu).unwrap().load_model().unwrap();
    assert_eq!(exact_logits_bits(&rel_ssm, &toks), exact_logits_bits(&m_ssm, &toks));

    let st_src = work.join("glm5_st_src");
    let g5_c = mc.glm5.as_ref().unwrap();
    let (Glm5Mixer::Kda(k0), Glm5Mixer::Dsa(d3), FeedForward::Moe(m3)) =
        (&g5_c.layers[0].mixer, &g5_c.layers[3].mixer, &g5_c.layers[3].mlp) else { unreachable!() };
    let (Linear::Dense { w: k0_w, .. }, Linear::Dense { w: d3_w, .. }, Linear::Dense { w: sh3_w, .. }) =
        (&k0.o_proj, &d3.o_proj, &m3.shared.as_ref().unwrap().mlp.down) else { unreachable!() };
    write_stub_safetensors_dir(&st_src, &[
        ("model.layers.0.linear_attn.o_proj.weight", k0_w),
        ("model.layers.3.self_attn.o_proj.weight", d3_w),
        ("model.layers.3.mlp.shared_experts.down_proj.weight", sh3_w),
    ]);
    let patches = collect_patched_tensors(&mc, &st_src, &sess).unwrap();
    let pnames: Vec<&str> = patches.iter().map(|p| p.name.as_str()).collect();
    assert_eq!(pnames, vec![
        "model.layers.0.linear_attn.o_proj.weight",
        "model.layers.3.self_attn.o_proj.weight",
        "model.layers.3.mlp.shared_experts.down_proj.weight",
    ]);
    drop(patches);

    let _g_sess = replay_edits_json(&mut mg, Some(&st_src), &sess.edits_json()).unwrap();
    assert_eq!(exact_logits_bits(&mg, &toks), edited_logits);

    // 5. GLM-5 mHC fails closed on residual-direction locators, directional writes, AddRank1, and MGS,
    //    while keeping explicit weight-space ops, probes, and export enabled; also check arch mismatch + steer refusal.
    let d_res = vec![1.0_f64 / 32.0_f64.sqrt(); 32];
    let d_f32: Vec<f32> = d_res.iter().map(|&x| x as f32).collect();
    let kda0_before = match &mc.glm5.as_ref().unwrap().layers[0].mixer { Glm5Mixer::Kda(k) => lin_bits(&k.o_proj), _ => unreachable!() };
    assert_eq!(err_msg(sess.apply(&mut mc, &EditOp::ProjectColumns { layer: 0, target: ColumnTarget::LinearAttnOut, cols: vec![0], dir_f32: d_f32.clone(), alpha: 0.5, norm_preserving: false }).unwrap_err()), GLM5_MHC_DIRECTIONAL_REFUSAL);
    assert_eq!(err_msg(sess.apply(&mut mc, &EditOp::ProjectColumns { layer: 3, target: ColumnTarget::AttnOut, cols: vec![0], dir_f32: d_f32.clone(), alpha: 0.5, norm_preserving: false }).unwrap_err()), GLM5_MHC_DIRECTIONAL_REFUSAL);
    assert_eq!(err_msg(sess.apply(&mut mc, &EditOp::AddRank1 { layer: 0, target: ColumnTarget::DenseMlp, cols: vec![0], u_f32: d_f32.clone(), v_f32: vec![1.0], alpha: 0.5 }).unwrap_err()), GLM5_MHC_DIRECTIONAL_REFUSAL);
    sess.set_allow_routed_experts(true);
    assert_eq!(err_msg(sess.apply(&mut mc, &EditOp::ProjectExpertColumns { layer: 3, target: ExpertTarget::MoeDown, expert: 0, cols: vec![0], dir_f32: d_f32.clone(), alpha: 0.5, norm_preserving: false }).unwrap_err()), GLM5_MHC_DIRECTIONAL_REFUSAL);
    sess.set_allow_routed_experts(false);
    assert_eq!(err_msg(sess.seed_protected_ffn_direction(0, &d_res).unwrap_err()), GLM5_MHC_DIRECTIONAL_REFUSAL);
    assert_eq!(err_msg(sess.project_candidate(3, TensorTarget::AttnOut, &d_res).unwrap_err()), GLM5_MHC_DIRECTIONAL_REFUSAL);
    assert_eq!(err_msg(sess.commit_direction(3, TensorTarget::SharedDown, &d_res).unwrap_err()), GLM5_MHC_DIRECTIONAL_REFUSAL);
    assert_eq!(err_msg(locate_down_proj_columns(&mc, 0, ColumnTarget::LinearAttnOut, &d_res, None, None, 2).unwrap_err()), GLM5_MHC_DIRECTIONAL_REFUSAL);
    assert_eq!(err_msg(locate_attention_heads(&mc, 3, &d_res, &[1.0; 4], &[0.5; 4], 2).unwrap_err()), GLM5_MHC_DIRECTIONAL_REFUSAL);
    assert_eq!(err_msg(locate_attention_heads_differential(&mc, 3, &d_res, ao_c[2].as_ref().unwrap(), ao_c[2].as_ref().unwrap(), 2).unwrap_err()), GLM5_MHC_DIRECTIONAL_REFUSAL);
    assert_eq!(err_msg(locate_moe_expert_columns(&mc, 3, ExpertTarget::MoeDown, &d_res, &mlp_c[1], &mlp_c[1], 2).unwrap_err()), GLM5_MHC_DIRECTIONAL_REFUSAL);
    assert_eq!(match &mc.glm5.as_ref().unwrap().layers[0].mixer { Glm5Mixer::Kda(k) => lin_bits(&k.o_proj), _ => unreachable!() }, kda0_before);
    // Explicit weight-space AddLowRank remains enabled on GLM-5 mHC.
    sess.snapshot();
    sess.apply(&mut mc, &EditOp::AddLowRank { layer: 0, target: ColumnTarget::LinearAttnOut, cols: Some(vec![0, 1]), rank: 1, u_f64: vec![0.1; 32], v_f64: vec![0.2, -0.1] }).unwrap();
    assert!(sess.rollback(&mut mc).unwrap());
    // GGUF arch mismatch refused on GLM-5 LinearAttnOut export; steer refused on GLM-5 probes.
    let kimi_wrong = work.join("wrong_arch_kimi.gguf");
    std::fs::write(&kimi_wrong, build_kimi_linear_gguf(0x4142)).unwrap();
    let arch_err = save_patched_gguf_cow(&kimi_wrong, &work.join("bad_out.gguf"), &m_ssm, &s_ssm).unwrap_err();
    assert!(matches!(arch_err, Error::Unsupported(_)));
    assert!(err_msg(arch_err).contains("expected GLM-5 general.architecture"));
    let mut steered = Gguf::open(&gguf_kda, Device::Cpu).unwrap().load_model().unwrap();
    let steer_dir = Array::from_slice(&[0.0_f32; 32], &[32], Device::Cpu).unwrap();
    steered.steer = Some(ResidualSteer::new(0, PositionTarget::All, SteerOp::AddDirection { dir: steer_dir, alpha: 1.0 }).unwrap());
    assert!(matches!(steered.attention_o_inputs_at(&toks, &[0], None, 1), Err(Error::Unsupported(_))));

    // 6. GLM-5.4 GlmLoop (`loop_cfg.is_some()`) remains fail-closed refused (deferred).
    let mut looped = Gguf::open(&gguf_kda, Device::Cpu).unwrap().load_model().unwrap();
    looped.glm5.as_mut().unwrap().config.loop_cfg = Some(Glm5LoopConfig {
        loop_start: 1, loop_end: 3, loop_cycles: 2, loop_swa_window: 8, loop_gate_norm_cast_bf16: true,
    });
    assert!(matches!(check_wsp_supported(&looped), Err(Error::Unsupported(_))));
    assert!(matches!(looped.attention_o_inputs_at(&toks, &[0], None, 1), Err(Error::Unsupported(_))));
    assert!(matches!(looped.mlp_activations_at(&toks, &[0], None, 1), Err(Error::Unsupported(_))));
}

#[test]
fn kimi_linear_kda_nope_mla_spine_probe_edit_and_cow_gguf_0ulp() {
    let _g = TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let work = TmpPath::dir("wsp-kimi-linear", "work");
    let gguf_path = work.join("kimi.gguf");
    std::fs::write(&gguf_path, build_kimi_linear_gguf(0x4141)).unwrap();

    let mg = Gguf::open(&gguf_path, Device::Gpu).unwrap().load_model().unwrap();
    let mut mc = Gguf::open(&gguf_path, Device::Cpu).unwrap().load_model().unwrap();
    check_wsp_supported(&mg).unwrap();

    let toks = [1u32, 8, 12, 4, 15];
    let qpos = [1usize, 3];
    let aw_g = mg.attention_weights_at(&toks, &[0, 1], &qpos, 1).unwrap();
    let aw_c = mc.attention_weights_at(&toks, &[0, 1], &qpos, 1).unwrap();
    assert!(aw_g[0].is_none() && aw_c[0].is_none());
    assert_eq!(aw_g[1].as_ref().unwrap().weights.to_bits().unwrap(), aw_c[1].as_ref().unwrap().weights.to_bits().unwrap());

    let ao_g = mg.attention_o_inputs_at(&toks, &[0, 1], Some(&qpos), 1).unwrap();
    let ao_c = mc.attention_o_inputs_at(&toks, &[0, 1], Some(&qpos), 1).unwrap();
    for l in 0..2 {
        assert_eq!(ao_g[l].as_ref().unwrap().o_input.to_bits().unwrap(), ao_c[l].as_ref().unwrap().o_input.to_bits().unwrap());
    }
    let mlp_g = mg.mlp_activations_at(&toks, &[0, 1], Some(&qpos), 1).unwrap();
    let mlp_c = mc.mlp_activations_at(&toks, &[0, 1], Some(&qpos), 1).unwrap();
    match (&mlp_g[1].kind, &mlp_c[1].kind) {
        (MlpActivationKind::Moe { shared_act: Some(sg), .. }, MlpActivationKind::Moe { shared_act: Some(sc), .. }) => {
            assert_eq!(sg.to_bits().unwrap(), sc.to_bits().unwrap());
        }
        _ => panic!("expected Moe+SharedExpert tap on Kimi-Linear layer 1"),
    }

    let orig_logits = exact_logits_bits(&mc, &toks);
    assert_eq!(exact_logits_bits(&mg, &toks), orig_logits);
    let kimi_gg = Gguf::open(&gguf_path, Device::Cpu).unwrap();
    if let Glm5Mixer::Kda(k) = &mut mc.glm5.as_mut().unwrap().layers[0].mixer {
        k.o_proj = Linear::Dense { w: kimi_gg.array("blk.0.attn_output.weight").unwrap(), bias: None };
        assert!(lin_mapped(&k.o_proj));
    }
    let mut pre = WeightEditSession::new(&mc).unwrap();
    assert_eq!(err_msg(pre.apply(&mut mc, &EditOp::ScaleColumns { layer: 0, target: ColumnTarget::LinearAttnOut, cols: vec![0], scale: 0.5 }).unwrap_err()), MAPPED_REFUSAL);
    drop(pre);

    assert_eq!(detach_mapped_float_wsp_targets(&mut mc).unwrap(), 1);
    if let Glm5Mixer::Kda(k) = &mc.glm5.as_ref().unwrap().layers[0].mixer {
        assert!(!lin_mapped(&k.o_proj));
    }
    let mut sess = WeightEditSession::new(&mc).unwrap();
    sess.snapshot();
    sess.apply(&mut mc, &EditOp::ScaleColumns { layer: 0, target: ColumnTarget::LinearAttnOut, cols: vec![0, 3], scale: 0.5 }).unwrap();
    sess.apply(&mut mc, &EditOp::ScaleColumns { layer: 1, target: ColumnTarget::AttnOut, cols: vec![1, 2], scale: 0.75 }).unwrap();
    sess.apply(&mut mc, &EditOp::ScaleColumns { layer: 1, target: ColumnTarget::SharedExpert, cols: vec![0], scale: 0.5 }).unwrap();
    assert_ne!(exact_logits_bits(&mc, &toks), orig_logits);
    assert!(sess.rollback(&mut mc).unwrap());
    assert_eq!(exact_logits_bits(&mc, &toks), orig_logits);

    sess.apply(&mut mc, &EditOp::ScaleColumns { layer: 0, target: ColumnTarget::LinearAttnOut, cols: vec![0, 3], scale: 0.5 }).unwrap();
    sess.apply(&mut mc, &EditOp::ScaleColumns { layer: 1, target: ColumnTarget::AttnOut, cols: vec![1, 2], scale: 0.75 }).unwrap();
    sess.apply(&mut mc, &EditOp::ScaleColumns { layer: 1, target: ColumnTarget::SharedExpert, cols: vec![0], scale: 0.5 }).unwrap();
    let edited_logits = exact_logits_bits(&mc, &toks);
    let out_gguf = work.join("kimi_patched.gguf");
    assert_eq!(save_patched_gguf_cow(&gguf_path, &out_gguf, &mc, &sess).unwrap().tensors_patched, 3);
    let reloaded = Gguf::open(&out_gguf, Device::Cpu).unwrap().load_model().unwrap();
    assert_eq!(exact_logits_bits(&reloaded, &toks), edited_logits);
}

#[test]
fn mla_kda_mhc_frozen_target_denylist_verbatim() {
    let frozen = [
        "model.layers.0.self_attn.kv_a_proj_with_mqa.weight",
        "blk.0.attn_kv_a_mqa.weight",
        "model.layers.0.self_attn.q_a_proj.weight",
        "blk.0.attn_q_a.weight",
        "model.layers.0.self_attn.w_uk.weight",
        "blk.0.attn_k_b.weight",
        "blk.0.attn_v_b.weight",
        "model.layers.3.self_attn.indexer.wk.weight",
        "blk.3.indexer_q.weight",
        "blk.3.indexer_weights.weight",
        "model.layers.0.linear_attn.a_log",
        "blk.0.kda_a_log",
        "blk.0.ssm_a",
        "model.layers.0.linear_attn.dt_bias",
        "blk.0.kda_dt_bias",
        "model.layers.0.linear_attn.conv_w",
        "blk.0.kda_conv1d.weight",
        "blk.0.ssm_conv1d_q.weight",
        "model.layers.0.mhc.b_pre",
        "model.layers.0.mhc.b_post",
        "model.layers.0.mhc.b_res",
        "blk.0.attn_mhc_pre.bias",
        "blk.0.ffn_mhc_res.bias",
        "model.layers.0.attn_mhc.proj.weight",
        "model.layers.0.ffn_mhc.proj.weight",
    ];
    for name in frozen {
        assert_eq!(err_msg(check_safe_target_name(name, false).unwrap_err()), safe_err(name));
        assert_eq!(err_msg(check_safe_target_name(name, true).unwrap_err()), safe_err(name), "opt-in routed experts must never unfreeze {name}");
    }
    assert_eq!(classify_edit_target("model.layers.0.attn_mhc.proj.weight"), SafeTargetClass::RefusedMhcSinkhornBias);
    assert_eq!(classify_edit_target("model.layers.0.ffn_mhc.proj.weight"), SafeTargetClass::RefusedMhcSinkhornBias);
    assert_eq!(classify_edit_target("model.layers.0.self_attn.w_uv_proj.weight"), SafeTargetClass::RefusedMlaOrDsaBottleneck);
    for routed in ["blk.1.ffn_down_exps.weight", "model.layers.1.mlp.experts.0.down_proj.weight"] {
        assert_eq!(err_msg(check_safe_target_name(routed, false).unwrap_err()), safe_err(routed));
        check_safe_target_name(routed, true).unwrap();
    }
    for safe in [
        "model.layers.0.self_attn.o_proj.weight",
        "blk.0.attn_output.weight",
        "model.layers.1.mlp.shared_experts.down_proj.weight",
        "model.layers.1.mlp.shared_expert.down_proj.weight",
        "blk.1.ffn_down_shexp.weight",
        "blk.0.kda_out.weight",
        "blk.0.ssm_out.weight",
        "model.layers.0.linear_attn.o_proj.weight",
        "model.layers.0.mlp.down_proj.weight",
        "blk.0.ffn_down.weight",
    ] {
        check_safe_target_name(safe, false).unwrap();
    }
}
