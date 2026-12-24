//! Smoke (a), Smoke (b), router simplex, worst-slot 48-slot guard, multi-pass cancellation,
//! per-layer `Experts::Dense` boundary, and NVFP4 `.scale` GGUF loader proofs.

use super::tmp_path::TmpPath;
use super::{Ink2FixtureOpts, encode_tensor_bytes, synth_vals, write_ink2_gguf};
use rustymetal::gguf::{ArrayValue, GgmlType, Gguf, Value};
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use rustymetal::inkling2::{
    WspProbeTarget, check_inkling2_router_drift_worst_slot, probe_inkling2_step, shortconv,
};
use rustymetal::nn::Linear;
use rustymetal::wsp::{
    ColumnTarget, DEFAULT_MAX_ROUTER_TV, EditOp, ExpertTarget, PassSlotInput, RouterDriftConfig,
    TensorTarget, WeightEditSession, detach_mapped_float_wsp_targets,
    locate_columns_differential_t0, locate_columns_multipass_t0, locate_down_proj_columns,
    moe_router_drift_t0, save_patched_gguf_cow,
};
use rustymetal::{Array, Device, Dtype, Error};
use std::path::Path;

#[test]
fn smoke_a_looped_24l_48slot_edit_rollback_and_cow_reload() {
    let _shared = super::GLOBAL_COUNTERS_LOCK.read().unwrap();
    let dir = TmpPath::dir("wsp-ink2", "smoke-a");
    let base_gguf = dir.join("ink2_24l.gguf");
    let out_gguf = dir.join("ink2_24l_edited.gguf");
    let opts = Ink2FixtureOpts::official_24l_48slot();
    write_ink2_gguf(&base_gguf, &opts);

    let g = Gguf::open(&base_gguf, Device::Gpu).unwrap();
    let mut model = g.load_model().unwrap();
    drop(g);
    let _ = detach_mapped_float_wsp_targets(&mut model).unwrap();

    let toks = [1u32, 3, 5, 7, 9, 11, 13, 15];
    let qpos = [2usize, 4, 6];

    let base_step =
        probe_inkling2_step(&model, &toks, &qpos, WspProbeTarget::Attention).unwrap();
    assert_eq!(base_step.accum.n_phys, 24);
    assert_eq!(base_step.accum.n_slots, 48);

    // Official slot map: ip = 10 maps to il = 10, 28, 40 (core = [6, 18) x 3).
    let ip10_slots: Vec<usize> = base_step
        .accum
        .slots
        .iter()
        .filter(|s| s.phys_layer == 10)
        .map(|s| s.slot_il)
        .collect();
    assert_eq!(ip10_slots, vec![10, 28, 40], "ip=10 must map to [10, 28, 40]");

    let base_logits_bits = base_step.logits.to_bits().unwrap();
    let base_slot_bits: Vec<Vec<u64>> = base_step
        .accum
        .slots
        .iter()
        .map(|s| s.contrast_mean.iter().map(|x| x.to_bits()).collect())
        .collect();

    let mut session = WeightEditSession::new(&model).unwrap();
    // Logical param count includes full [E, D, I] & [E, 2*I, D] Q8_0 MoE elements (>> packed words).
    let min_moe_logical = 24u64 * (opts.n_exp as u64) * (opts.d as u64) * (3 * opts.im as u64);
    assert!(
        session.total_model_params() > min_moe_logical,
        "total_model_params {} must count logical quantized MoE shapes (> {min_moe_logical})",
        session.total_model_params()
    );

    session.snapshot();
    let dir_f32: Vec<f32> = (0..opts.d).map(|i| if i % 2 == 0 { 0.5 } else { -0.3 }).collect();
    session
        .apply(
            &mut model,
            &EditOp::ProjectColumns {
                layer: 10,
                target: ColumnTarget::AttnOut,
                cols: vec![0, 3, 7, 15],
                dir_f32,
                alpha: 1.0,
                norm_preserving: false,
            },
        )
        .unwrap();

    let edit_step =
        probe_inkling2_step(&model, &toks, &qpos, WspProbeTarget::Attention).unwrap();
    let edit_logits_bits = edit_step.logits.to_bits().unwrap();
    assert_ne!(edit_logits_bits, base_logits_bits, "ProjectColumns on ip=10 must change logits");

    // Export CoW GGUF and verify 0-ULP reload & src_dt preservation.
    let summary = save_patched_gguf_cow(&base_gguf, &out_gguf, &model, &session).unwrap();
    assert!(summary.used_cow, "APFS CoW expected on macOS test volume");
    let expected_bytes = (opts.d * opts.h * opts.hd * Dtype::BF16.size()) as u64;
    assert_eq!(summary.bytes_written, expected_bytes);
    assert_eq!(summary.tensors_patched, 1);
    let partials: Vec<_> = std::fs::read_dir(&*dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.file_name().to_string_lossy().ends_with(".partial"))
        .collect();
    assert!(partials.is_empty(), "leftover .partial files: {partials:?}");

    let g_re = Gguf::open(&out_gguf, Device::Gpu).unwrap();
    let m_re = g_re.load_model().unwrap();
    drop(g_re);
    let Linear::Dense { w: w_re, .. } = &m_re.inkling2.as_ref().unwrap().layers[10].o_proj else {
        panic!("expected dense o_proj");
    };
    assert_eq!(w_re.dtype(), Dtype::BF16, "reloaded weight dtype must match src_dt");
    let re_step = probe_inkling2_step(&m_re, &toks, &qpos, WspProbeTarget::Attention).unwrap();
    assert_eq!(
        re_step.logits.to_bits().unwrap(),
        edit_logits_bits,
        "reloaded CoW GGUF must match edited Exact logits 0-ULP"
    );

    // Rollback restores baseline logits and all 48 slot means 0-ULP.
    assert!(session.rollback(&mut model).unwrap());
    let rb_step =
        probe_inkling2_step(&model, &toks, &qpos, WspProbeTarget::Attention).unwrap();
    assert_eq!(
        rb_step.logits.to_bits().unwrap(),
        base_logits_bits,
        "rollback must restore baseline logits 0-ULP"
    );
    let rb_slot_bits: Vec<Vec<u64>> = rb_step
        .accum
        .slots
        .iter()
        .map(|s| s.contrast_mean.iter().map(|x| x.to_bits()).collect())
        .collect();
    assert_eq!(rb_slot_bits, base_slot_bits, "rollback must restore all 48 slot means 0-ULP");
}

#[test]
fn smoke_b_shortconv_pullback_sign_zero_gain_and_errors() {
    let _shared = super::GLOBAL_COUNTERS_LOCK.read().unwrap();
    let dir = TmpPath::dir("wsp-ink2", "smoke-b");
    let path = dir.join("ink2_conv.gguf");
    let mut opts = Ink2FixtureOpts::small_mixed();
    opts.float_ty = GgmlType::F32;
    opts.quant_non_targets = false;
    let mut custom_taps = vec![0.0_f32; opts.d];
    custom_taps[0] = -0.5_f32; // g = 1 + (-0.5) = +0.5 > 0 (raw tap < 0!)
    custom_taps[1] = -1.5_f32; // g = 1 + (-1.5) = -0.5 < 0 (monotonic sign flip)
    custom_taps[2] = -1.0_f32; // g = 1 + (-1.0) = 0.0 (sole active channel -> zero-direction refusal)
    opts.custom_attn_post_conv_last_tap = Some((1, custom_taps));
    write_ink2_gguf(&path, &opts);

    let g = Gguf::open(&path, Device::Cpu).unwrap();
    let mut model = g.load_model().unwrap();
    drop(g);
    let _ = detach_mapped_float_wsp_targets(&mut model).unwrap();

    // Set o_proj column 0 on layer 1 to all +1.0 so dot(d_eff, W[:, 0]) directly reveals the sign of d_eff[c].
    let mut sess = WeightEditSession::new(&model).unwrap();
    let conv_w = &model.inkling2.as_ref().unwrap().layers[1].attn_post_conv;
    let z_past = Array::from_slice(&vec![0.0f32; 3 * opts.d], &[1, 3, opts.d], Device::Cpu).unwrap();

    // Case 1: tap = -0.5 -> g = +0.5 > 0 -> d_eff[0] > 0; positive pre-conv step increases y[0] monotonically.
    let mut d0 = vec![0.0_f64; opts.d];
    d0[0] = 1.0;
    let neg_act = vec![2.0_f64; opts.h * opts.hd];
    let pos_act = vec![0.0_f64; opts.h * opts.hd];
    // Read o_proj col 0 sign and verify against shortconv output.
    let Linear::Dense { w: wo, .. } = &model.inkling2.as_ref().unwrap().layers[1].o_proj else {
        panic!()
    };
    let wo_vals = wo.to_vec().unwrap();
    let col_pos = (0..opts.h * opts.hd).find(|&c| wo_vals[c] > 0.05).unwrap();
    let scored_0 = locate_down_proj_columns(
        &model,
        1,
        ColumnTarget::AttnOut,
        &d0,
        Some(&neg_act),
        Some(&pos_act),
        opts.h * opts.hd,
    )
    .unwrap();
    assert!(
        scored_0.iter().any(|s| s.col == col_pos),
        "tap=-0.5 (g=+0.5>0) must score positive-entry column {col_pos} positively (dropped +1 would negate it)"
    );
    let cur_base = Array::from_slice(&vec![0.0f32; opts.d], &[1, 1, opts.d], Device::Cpu).unwrap();
    let mut cur_step = vec![0.0f32; opts.d];
    cur_step[0] = 1.0;
    let cur_p = Array::from_slice(&cur_step, &[1, 1, opts.d], Device::Cpu).unwrap();
    let y0 = shortconv(&z_past, &cur_base, conv_w, None).unwrap().0.to_vec().unwrap()[0];
    let y1 = shortconv(&z_past, &cur_p, conv_w, None).unwrap().0.to_vec().unwrap()[0];
    assert!(y1 > y0, "tap=-0.5: positive pre-conv step must increase y monotonically ({y1} <= {y0})");

    // Case 2: tap = -1.5 -> g = -0.5 < 0 -> d_eff[1] < 0; positive pre-conv step decreases y[1] monotonically.
    let mut d1 = vec![0.0_f64; opts.d];
    d1[1] = 1.0;
    let col_neg = (0..opts.h * opts.hd)
        .find(|&c| wo_vals[opts.h * opts.hd + c] < -0.05)
        .unwrap();
    let scored_1 = locate_down_proj_columns(
        &model,
        1,
        ColumnTarget::AttnOut,
        &d1,
        Some(&neg_act),
        Some(&pos_act),
        opts.h * opts.hd,
    )
    .unwrap();
    assert!(
        scored_1.iter().any(|s| s.col == col_neg),
        "tap=-1.5 (g=-0.5<0) must flip sign so negative-entry column {col_neg} scores positively"
    );
    let mut cur_step1 = vec![0.0f32; opts.d];
    cur_step1[1] = 1.0;
    let cur_p1 = Array::from_slice(&cur_step1, &[1, 1, opts.d], Device::Cpu).unwrap();
    let y0_1 = shortconv(&z_past, &cur_base, conv_w, None).unwrap().0.to_vec().unwrap()[1];
    let y1_1 = shortconv(&z_past, &cur_p1, conv_w, None).unwrap().0.to_vec().unwrap()[1];
    assert!(y1_1 < y0_1, "tap=-1.5: positive pre-conv step must decrease y monotonically ({y1_1} >= {y0_1})");

    // Case 3: tap = -1.0 (sole active channel) -> exact pinned string #9.
    let mut d2_f32 = vec![0.0_f32; opts.d];
    d2_f32[2] = 1.0;
    let err_zero = sess
        .apply(
            &mut model,
            &EditOp::ProjectColumns {
                layer: 1,
                target: ColumnTarget::AttnOut,
                cols: vec![0],
                dir_f32: d2_f32.clone(),
                alpha: 1.0,
                norm_preserving: false,
            },
        )
        .unwrap_err();
    assert_eq!(
        err_zero.to_string(),
        Error::InvalidArgument("direction vector must be finite and non-zero".into()).to_string()
    );

    // Case 4: empty shortconv taps -> exact pinned string #8.
    let saved_taps = std::mem::take(&mut model.inkling2.as_mut().unwrap().layers[1].attn_post_conv.taps);
    let err_empty = locate_down_proj_columns(
        &model,
        1,
        ColumnTarget::AttnOut,
        &d0,
        Some(&neg_act),
        Some(&pos_act),
        4,
    )
    .unwrap_err();
    assert!(
        matches!(err_empty, Error::InvalidArgument(ref s) if s == "effective_dir_f64: Inkling 2 shortconv has no taps"),
        "expected pinned string #8, got {err_empty:?}"
    );
    model.inkling2.as_mut().unwrap().layers[1].attn_post_conv.taps = saved_taps;
}

#[test]
fn router_simplex_worst_slot_guard_and_multipass_cancellation() {
    // 1. Host fixture: K = 4, uniform 0.25_f32, 1 swapped index -> exact 0-ULP TV and D_JS.
    let base_tok = vec![(0u16, 0.25_f32), (1, 0.25), (2, 0.25), (3, 0.25)];
    let edit_tok = vec![(0u16, 0.25_f32), (1, 0.25), (2, 0.25), (4, 0.25)];
    let stats = moe_router_drift_t0(&[base_tok.as_slice()], &[edit_tok.as_slice()]).unwrap();
    assert_eq!(stats.mean_tv.to_bits(), 0.25_f64.to_bits());
    assert_eq!(
        stats.mean_d_js_nats.to_bits(),
        (0.25_f64 * reference::rope::ln_f64(2.0)).to_bits()
    );

    // 2. 48-slot guard fixture: 47 slots zero drift, 1 single slot il=37 exceeds DEFAULT_MAX_ROUTER_TV.
    //    MUST REJECT (proving max worst-slot enforcement, NOT 48-slot mean which would be 0.25/48 << 0.10).
    let base_48: Vec<Vec<Vec<(u16, f32)>>> = (0..48).map(|_| vec![base_tok.clone()]).collect();
    let mut edit_48 = base_48.clone();
    edit_48[37] = vec![edit_tok.clone()];
    let cfg = RouterDriftConfig::default();
    assert!(
        stats.mean_tv > DEFAULT_MAX_ROUTER_TV && (stats.mean_tv / 48.0) < DEFAULT_MAX_ROUTER_TV
    );
    let rep = check_inkling2_router_drift_worst_slot(&base_48, &edit_48, &cfg).unwrap();
    assert!(!rep.passed, "single failing virtual slot il=37 MUST reject");
    assert_eq!(rep.worst_slot_il, 37);
    assert_eq!(rep.max_tv.to_bits(), 0.25_f64.to_bits());

    // 3. |slots| == 1 matches locate_columns_differential_t0 0-ULP.
    let (d_model, d_ff) = (8usize, 6usize);
    let w = synth_vals(d_model * d_ff, 77, 0.5);
    let d_eff: Vec<f64> = (0..d_model).map(|i| (i as f64 + 1.0) * 0.1).collect();
    let neg: Vec<f64> = vec![1.0, -0.5, 2.0, 0.3, -1.2, 0.8];
    let pos: Vec<f64> = vec![0.2, 0.4, 0.1, 0.9, -0.1, 0.2];
    let ref_single =
        locate_columns_differential_t0(&w, d_model, d_ff, &d_eff, &neg, &pos, d_ff).unwrap();
    let mp_single = locate_columns_multipass_t0(
        &w,
        d_model,
        d_ff,
        &[PassSlotInput { slot_il: 10, d_eff: &d_eff, mean_act_neg: &neg, mean_act_pos: &pos }],
        d_ff,
    )
    .unwrap();
    assert_eq!(mp_single.len(), ref_single.len());
    for ((c1, s1), (c2, s2)) in mp_single.iter().zip(&ref_single) {
        assert_eq!(c1, c2);
        assert_eq!(s1.to_bits(), s2.to_bits(), "|slots|==1 must match 0-ULP");
    }

    // 4. 3-pass opposing-sign cancellation before filtering > 0.0.
    //    Use W = I_4 (d_model = 4, d_ff = 4), unit d_eff_k = e_k so proj_k(col) = 1.0 for matching col.
    let w_id = vec![
        1.0_f32, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0,
    ];
    let d_all = vec![1.0_f64, 1.0, 1.0, 1.0]; // norm = 2.0 -> proj = 0.5 for every col
    // col 0: (+10) + (-6) + (-6) = -2 -> net -1.0 -> MUST be canceled (filtered out)!
    // col 1: (-2) + (+4) + (+4) = +6 -> net +3.0 -> MUST survive!
    // col 2: (+2) + (+2) + (-4) = 0 -> net 0.0 -> filtered out!
    // col 3: (+1) + (+1) + (+1) = +3 -> net +1.5 -> survives!
    let zeros = vec![0.0_f64; 4];
    let n0 = vec![10.0, -2.0, 2.0, 1.0];
    let n1 = vec![-6.0, 4.0, 2.0, 1.0];
    let n2 = vec![-6.0, 4.0, -4.0, 1.0];
    // Pass in non-sorted slot_il order (40, 10, 28) to also prove ascending il sorting!
    let slots = [
        PassSlotInput { slot_il: 40, d_eff: &d_all, mean_act_neg: &n2, mean_act_pos: &zeros },
        PassSlotInput { slot_il: 10, d_eff: &d_all, mean_act_neg: &n0, mean_act_pos: &zeros },
        PassSlotInput { slot_il: 28, d_eff: &d_all, mean_act_neg: &n1, mean_act_pos: &zeros },
    ];
    let res = locate_columns_multipass_t0(&w_id, 4, 4, &slots, 4).unwrap();
    assert_eq!(res.len(), 2, "only col 1 (+3.0) and col 3 (+1.5) survive cancellation: {res:?}");
    assert_eq!(res[0].0, 1);
    assert_eq!(res[0].1.to_bits(), (((-1.0_f64) + 2.0_f64) + 2.0_f64).to_bits());
    assert_eq!(res[1].0, 3);
    assert_eq!(res[1].1.to_bits(), (((0.5_f64) + 0.5_f64) + 0.5_f64).to_bits());
}

#[test]
fn per_layer_experts_dense_boundary_and_nvfp4_scale_loader_fix() {
    let _shared = super::GLOBAL_COUNTERS_LOCK.read().unwrap();
    let dir = TmpPath::dir("wsp-ink2", "per-layer-moe");
    // Heterogeneous: layer 0 quantized Q8_0 MoE, layer 1 BF16 Experts::Dense MoE!
    let path = dir.join("hetero.gguf");
    let mut opts = Ink2FixtureOpts::small_mixed();
    opts.float_moe_layers = vec![false, true, false, false, false, false];
    write_ink2_gguf(&path, &opts);

    let g = Gguf::open(&path, Device::Gpu).unwrap();
    let mut model = g.load_model().unwrap();
    drop(g);
    let _ = detach_mapped_float_wsp_targets(&mut model).unwrap();

    let toks = [1u32, 2, 3, 4];
    let step = probe_inkling2_step(&model, &toks, &[1, 2], WspProbeTarget::Moe).unwrap();
    for s in &step.accum.slots {
        if s.phys_layer == 1 {
            assert!(s.moe_uncond_mean.is_some(), "layer 1 (Experts::Dense) must tap moe_act");
        } else {
            assert!(s.moe_uncond_mean.is_none(), "layer {} (Experts::Gguf) must skip moe_act", s.phys_layer);
        }
    }

    let mut sess = WeightEditSession::new(&model).unwrap();
    sess.set_allow_routed_experts(true);
    // Explicit MoeDown op on quantized layer 0 hits pinned string #16.
    let err16 = sess
        .apply(
            &mut model,
            &EditOp::ScaleExpertColumns {
                layer: 0,
                target: ExpertTarget::MoeDown,
                expert: 0,
                cols: vec![0],
                scale: 0.5,
            },
        )
        .unwrap_err();
    assert!(
        matches!(err16, Error::Unsupported(ref s) if s == "inkling2 wsp probe: --target moe requires dense float ffn_down_exps (layer 0 is quantized or offloaded)"),
        "expected pinned string #16, got {err16:?}"
    );
    // Explicit MoeDown op on Experts::Dense layer 1 succeeds and rolls back 0-ULP.
    let base_bits = model.forward(&toks, &mut model.new_cache(), false).unwrap().to_bits().unwrap();
    sess.snapshot();
    sess.apply(
        &mut model,
        &EditOp::ScaleExpertColumns {
            layer: 1,
            target: ExpertTarget::MoeDown,
            expert: 0,
            cols: vec![0, 1, 2],
            scale: 0.25,
        },
    )
    .unwrap();
    assert!(sess.rollback(&mut model).unwrap());
    assert_eq!(
        model.forward(&toks, &mut model.new_cache(), false).unwrap().to_bits().unwrap(),
        base_bits
    );

    // All-quant-MoE Inkling 2: probe_inkling2_step(..., Moe) hits pinned string #18.
    let path_q = dir.join("all_q_moe.gguf");
    write_ink2_gguf(&path_q, &Ink2FixtureOpts::small_mixed());
    let gq = Gguf::open(&path_q, Device::Cpu).unwrap();
    let mq = gq.load_model().unwrap();
    drop(gq);
    let err18 = probe_inkling2_step(&mq, &toks, &[0], WspProbeTarget::Moe).err().unwrap();
    assert!(
        matches!(err18, Error::Unsupported(ref s) if s == "--target moe refused: model has no float MoE down_proj targets (use --target attention or --target auto)"),
        "expected pinned string #18, got {err18:?}"
    );

    // NVFP4 companion `.scale` fix (`gguf/inkling2.rs:431`): GGUF with NVFP4 weight + `.scale` loads cleanly.
    let nv_path = dir.join("nvfp4_scale.gguf");
    write_nvfp4_scale_ink2_gguf(&nv_path);
    let gnv = Gguf::open(&nv_path, Device::Cpu).unwrap();
    let mnv = gnv.load_model().unwrap();
    assert!(mnv.inkling2.is_some());
}

fn write_nvfp4_scale_ink2_gguf(path: &Path) {
    let arch = "inkling2";
    let (d, h, hkv, hd) = (64usize, 4usize, 2usize, 16usize);
    let (d_rel, rel_ext, swa_w, k_conv) = (4usize, 8usize, 4usize, 4usize);
    let (n_exp, top_k, im, v_pad, v_unpad) = (2usize, 1usize, 64usize, 64usize, 50usize);
    let k = |s: &str| format!("{arch}.{s}");
    let md = vec![
        ("general.architecture".into(), Value::String(arch.into())),
        (k("block_count"), Value::U32(1)),
        (k("context_length"), Value::U32(64)),
        (k("embedding_length"), Value::U32(d as u32)),
        (k("feed_forward_length"), Value::U32(im as u32)),
        (k("attention.head_count"), Value::Array(ArrayValue::U32(vec![h as u32]))),
        (k("attention.head_count_kv"), Value::Array(ArrayValue::U32(vec![hkv as u32]))),
        (k("attention.key_length"), Value::U32(hd as u32)),
        (k("attention.value_length"), Value::U32(hd as u32)),
        (k("attention.layer_norm_rms_epsilon"), Value::F32(1e-6)),
        (k("rope.dimension_count"), Value::U32(0)),
        (k("vocab_size"), Value::U32(v_pad as u32)),
        (k("vocab_size_unpadded"), Value::U32(v_unpad as u32)),
        (k("expert_count"), Value::U32(n_exp as u32)),
        (k("expert_used_count"), Value::U32(top_k as u32)),
        (k("expert_feed_forward_length"), Value::U32(im as u32)),
        (k("expert_weights_scale"), Value::F32(1.0)),
        (k("activation.situ_beta"), Value::F32(4.0)),
        (k("activation.situ_linear_beta"), Value::F32(25.0)),
        (k("attn_res.block_size"), Value::U32(1)),
        (k("shortconv.l_cache"), Value::U32(k_conv as u32)),
        (k("final_logit_softcapping"), Value::F32(0.0)),
        (k("attention.sliding_window"), Value::U32(swa_w as u32)),
        (k("attention.sliding_window_pattern"), Value::Array(ArrayValue::Bool(vec![true]))),
        (k("attention.relative_length"), Value::U32(d_rel as u32)),
        (k("attention.relative_extent"), Value::U32(rel_ext as u32)),
        (k("attention.qk_clip"), Value::F32(6.0)),
        (k("attention.relative_clip"), Value::F32(3.0)),
        (k("attention.log_scale_floor"), Value::U32(3)),
        (k("attention.log_scale_alpha"), Value::F32(0.25)),
    ];
    let mut entries: Vec<(TensorSpec, Vec<u8>)> = Vec::new();
    let mut add = |name: &str, ty: GgmlType, dims: Vec<usize>| {
        let n_el: usize = dims.iter().product();
        let bytes = encode_tensor_bytes(&vec![0.1f32; n_el], ty);
        entries.push((TensorSpec { name: name.into(), ty, dims }, bytes));
    };
    add("token_embd.weight", GgmlType::BF16, vec![d, v_pad]);
    add("token_embd_norm.weight", GgmlType::F32, vec![d]);
    add("output_norm.weight", GgmlType::F32, vec![d]);
    add("output_res_query.weight", GgmlType::F32, vec![d]);
    add("output.weight", GgmlType::BF16, vec![d, v_pad]);
    add("blk.0.attn_q.weight", GgmlType::BF16, vec![d, h * hd]);
    add("blk.0.attn_k.weight", GgmlType::BF16, vec![d, hkv * hd]);
    add("blk.0.attn_v.weight", GgmlType::BF16, vec![d, hkv * hd]);
    add("blk.0.attn_output.weight", GgmlType::BF16, vec![h * hd, d]);
    add("blk.0.attn_gate.weight", GgmlType::BF16, vec![d, h * hd]);
    add("blk.0.attn_rel.weight", GgmlType::BF16, vec![d, h * d_rel]);
    add("blk.0.attn_sink_proj.weight", GgmlType::BF16, vec![d, h]);
    add("blk.0.attn_q_clip.weight", GgmlType::F32, vec![hd, h]);
    add("blk.0.attn_rel_clip.weight", GgmlType::F32, vec![d_rel, h]);
    add("blk.0.attn_rel_bias.weight", GgmlType::F32, vec![d_rel, swa_w]);
    add("blk.0.attn_k_conv.weight", GgmlType::F32, vec![k_conv, hkv * hd]);
    add("blk.0.attn_v_conv.weight", GgmlType::F32, vec![k_conv, hkv * hd]);
    add("blk.0.attn_post_conv.weight", GgmlType::F32, vec![k_conv, d]);
    add("blk.0.ffn_post_conv.weight", GgmlType::F32, vec![k_conv, d]);
    add("blk.0.attn_norm.weight", GgmlType::F32, vec![d]);
    add("blk.0.ffn_res_query.weight", GgmlType::F32, vec![d]);
    add("blk.0.ffn_norm.weight", GgmlType::F32, vec![d]);
    add("blk.0.ffn_gate_inp.weight", GgmlType::F32, vec![d, n_exp]);
    add("blk.0.ffn_gate_up_exps.weight", GgmlType::NVFP4, vec![d, 2 * im, n_exp]);
    add("blk.0.ffn_gate_up_exps.scale", GgmlType::F32, vec![1]);
    add("blk.0.ffn_gate_up_exps.input_scale", GgmlType::F32, vec![1]);
    add("blk.0.ffn_down_exps.weight", GgmlType::NVFP4, vec![im, d, n_exp]);
    add("blk.0.ffn_down_exps.scale", GgmlType::F32, vec![1]);
    add("blk.0.ffn_down_exps.input_scale", GgmlType::F32, vec![1]);

    let specs: Vec<TensorSpec> = entries.iter().map(|(s, _)| s.clone()).collect();
    let file = std::fs::File::create(path).unwrap();
    let mut w = GgufWriter::new(file, &md, specs).unwrap();
    for (_, bytes) in &entries {
        w.write_tensor(bytes).unwrap();
    }
    w.finish().unwrap();
}

#[test]
fn pullback_space_mgs_protected_sequential_orthogonality_and_rollback() {
    let _shared = super::GLOBAL_COUNTERS_LOCK.read().unwrap();
    let dir = TmpPath::dir("wsp-ink2", "pullback-mgs");
    let path = dir.join("ink2_mgs.gguf");
    let mut opts = Ink2FixtureOpts::small_mixed();
    opts.float_ty = GgmlType::F32;
    opts.quant_non_targets = false;
    let d = opts.d;
    // Strongly non-uniform attn_post_conv tap_last on layer 1, including a zero-gain channel
    // (tap = -1.0 -> g = 0.0) and mixed positive/negative gains (g = 1 + tap).
    let pattern = [2.5f32, -0.5, -1.0, 0.75, -2.25, 1.25, -0.25, 3.0];
    let tap_last: Vec<f32> = (0..d).map(|c| pattern[c % pattern.len()]).collect();
    let g: Vec<f64> = tap_last.iter().map(|&t| 1.0_f64 + f64::from(t)).collect();
    opts.custom_attn_post_conv_last_tap = Some((1, tap_last));
    write_ink2_gguf(&path, &opts);

    let mut model = Gguf::open(&path, Device::Cpu).unwrap().load_model().unwrap();
    let _ = detach_mapped_float_wsp_targets(&mut model).unwrap();

    let mut session = WeightEditSession::new(&model).unwrap();
    let d_prot: Vec<f64> = (0..d)
        .map(|i| (((i as f64) * 1.13 + 0.3).sin()) * 0.8 + 0.1)
        .collect();
    session.seed_protected_ffn_direction(1, &d_prot).unwrap();

    // Helper: emulate EditOp::ProjectColumns single pullback on Vec<f32> direction -> unit u_hat.
    let pull_unit = |dir_f64: &[f64]| -> Vec<f64> {
        let dir_f32: Vec<f32> = dir_f64.iter().map(|&x| x as f32).collect();
        let pulled: Vec<f64> = dir_f32
            .iter()
            .zip(&g)
            .map(|(&x, &gi)| f64::from(x) * gi)
            .collect();
        let n = pulled.iter().map(|&x| x * x).sum::<f64>().sqrt();
        assert!(n > 0.0 && n.is_finite());
        pulled.into_iter().map(|x| x / n).collect()
    };
    let dot = |a: &[f64], b: &[f64]| -> f64 { a.iter().zip(b).map(|(&x, &y)| x * y).sum() };

    let d_raw_1: Vec<f64> = (0..d)
        .map(|i| (((i as f64) * 0.71 + 0.5).cos()) * 1.2 + 0.25)
        .collect();
    let d_raw_2: Vec<f64> = (0..d)
        .map(|i| (((i as f64) * 1.91 - 0.2).sin()) * 1.1 - 0.15)
        .collect();

    session.snapshot();
    let dir_1 = session.commit_direction(1, TensorTarget::AttnOut, &d_raw_1).unwrap();
    let u_1 = pull_unit(&dir_1);
    let prot_leak_1: f64 = d_prot
        .iter()
        .zip(&g)
        .zip(&u_1)
        .map(|((&p, &gi), &u)| p * (gi * u))
        .sum();
    assert!(
        prot_leak_1.abs() < 1e-6,
        "edit 1 must satisfy |d_prot^T (g * u_1)| < 1e-6, got {prot_leak_1}"
    );
    assert_eq!(dir_1[2], 0.0, "zero-gain channel (tap=-1.0) must be zeroed");

    // Prospective project_candidate on d_raw_2 must match commit_direction 0-ULP and satisfy both
    // protected orthogonality and edit-2 sequential orthogonality |u_1^T u_2| < 1e-6.
    let proj_2 = session.project_candidate(1, TensorTarget::AttnOut, &d_raw_2).unwrap();
    let dir_2 = session.commit_direction(1, TensorTarget::AttnOut, &d_raw_2).unwrap();
    assert_eq!(
        proj_2.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        dir_2.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        "project_candidate must match commit_direction 0-ULP"
    );
    let u_2 = pull_unit(&dir_2);
    let prot_leak_2: f64 = d_prot
        .iter()
        .zip(&g)
        .zip(&u_2)
        .map(|((&p, &gi), &u)| p * (gi * u))
        .sum();
    assert!(
        prot_leak_2.abs() < 1e-6,
        "edit 2 must satisfy |d_prot^T (g * u_2)| < 1e-6, got {prot_leak_2}"
    );
    let seq_dot = dot(&u_1, &u_2);
    assert!(
        seq_dot.abs() < 1e-6,
        "edit 2 must satisfy |u_1^T u_2| < 1e-6, got {seq_dot}"
    );

    // Collinear candidate (d_raw_1 again) must fail closed while committed.
    let err = session
        .project_candidate(1, TensorTarget::AttnOut, &d_raw_1)
        .unwrap_err();
    assert!(
        matches!(err, Error::InvalidArgument(ref s) if s.contains("collinear with basis")),
        "expected collinear rejection, got {err:?}"
    );

    // LIFO rollback unwinds both committed directions; re-committing d_raw_1 succeeds with identical bits.
    session.rollback(&mut model).unwrap();
    let dir_1_again = session.commit_direction(1, TensorTarget::AttnOut, &d_raw_1).unwrap();
    assert_eq!(
        dir_1_again.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        dir_1.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        "LIFO rollback must restore Inkling 2 committed basis exactly"
    );

    // L8: Inkling 2 block-boundary (`ip % attn_res_block_size == 0`) uniform `o_proj` scaling guard:
    // layer 0 is a block boundary (`0 % block_size == 0`), layer 1 is intra-block when `block_size == 2`.
    let in_f = model.config.num_heads * model.config.head_dim;
    let all_cols: Vec<usize> = (0..in_f).collect();
    assert!(matches!(
        session.apply(&mut model, &EditOp::ScaleColumns { layer: 0, target: ColumnTarget::AttnOut, cols: all_cols.clone(), scale: 0.5 }),
        Err(Error::InvalidArgument(ref s)) if s.contains("norm_depth_block")
    ));
    session.snapshot();
    // `scale == 0.0` and `scale < 0.0` allowed on block boundary; positive scaling allowed off-boundary (layer 1).
    session.apply(&mut model, &EditOp::ScaleColumns { layer: 0, target: ColumnTarget::AttnOut, cols: all_cols.clone(), scale: 0.0 }).unwrap();
    session.apply(&mut model, &EditOp::ScaleColumns { layer: 0, target: ColumnTarget::AttnOut, cols: all_cols.clone(), scale: -0.5 }).unwrap();
    if model.inkling2.as_ref().unwrap().config.attn_res_block_size > 1 {
        session.apply(&mut model, &EditOp::ScaleColumns { layer: 1, target: ColumnTarget::AttnOut, cols: all_cols, scale: 0.5 }).unwrap();
    }
    session.rollback(&mut model).unwrap();

    // L7: AddRank1 refused on Inkling 2.
    let d_hid = model.config.hidden_size;
    assert!(matches!(
        session.apply(&mut model, &EditOp::AddRank1 {
            layer: 0, target: ColumnTarget::AttnOut, cols: vec![0],
            u_f32: vec![1.0; d_hid], v_f32: vec![1.0], alpha: 0.5,
        }),
        Err(Error::Unsupported(_))
    ));
}
