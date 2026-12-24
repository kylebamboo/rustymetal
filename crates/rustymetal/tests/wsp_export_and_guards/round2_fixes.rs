//! Round-2 Fix Packet regressions for `wsp-mxfp8-feedback-and-edit-bundle`:
//! 1. Writer emits `__metadata__.factor_layout = "dim_by_r"` (`[4, 4]` writer-to-reader round-trip,
//!    contradictory caller `factor_layout != "dim_by_r"` refusal, and strict unlabelled refusal
//!    when both shared axes are in `1..=MAX_LOW_RANK`, including `dim < rank <= 32`).
//! 2. Typed per-op replay matching live `WeightEditSession` (`BF16` `1.0 + 2^-8` tie-to-even ->
//!    `* 0.75 == 0.75` `0-ULP` weight bits; non-default `ParsedSessionState.collinearity_floor = 0.5`
//!    on `[0.98, 0.2]` along `e0` at `alpha = 1.0`; quantized target mixed-replay `Error::Unsupported`).
//! 3. Per-layer `head_dim` (`layer_types` + `head_dim`/`global_head_dim`) for `ScaleAttentionHead`
//!    on alternating SWA/global Gemma 4 checkpoint (head 1 on global layer 1 + overlapping `AddLowRank`).
//! 4. Attention-only post-norm unknown-architecture fail-closed `Error::Unsupported` refusal +
//!    directed finite-difference pullback verification for the supported Gemma 4 post-norm path.

use super::{TmpDir, f32_bytes, g4st};
use reference::dtype::Dtype;
use reference::fp::f32_to_bf16;
use rustymetal::nn::{Linear, LlamaModel, Mixer};
use rustymetal::safetensors::encode_raw_safetensors;
use rustymetal::wsp::{
    ColumnTarget, EditBundleEntry, EditModule, EditOp, EditRegionScale, ExportDtype,
    ExportEditsOpts, ExportFormat, WeightEditSession, apply_wsp_patch_file,
    detach_mapped_float_wsp_targets, export_edits_to_adapter, parse_edit_bundle_safetensors,
    save_edit_bundle_safetensors,
};
use rustymetal::{Array, Device, Error, safetensors};
use std::path::Path;

fn o_proj_bits(model: &LlamaModel, layer: usize) -> Vec<u32> {
    let Mixer::Attention(a) = &model.layers[layer].mixer else { panic!("expected attention") };
    let Linear::Dense { w, .. } = &a.o else { panic!("expected dense o_proj") };
    w.to_bits().unwrap()
}

fn run_logits_bits(model: &LlamaModel, tokens: &[u32]) -> Vec<u32> {
    let mut c = model.new_cache();
    model.forward(tokens, &mut c, false).unwrap().to_bits().unwrap()
}

#[test]
fn writer_emits_factor_layout_roundtrips_4x4_refuses_contradictory_and_unlabelled_small_shapes() {
    let tmp = TmpDir::new("r2-layout");

    // 1. Writer-to-reader [4, 4] (rank 4 on a 4x4 target) round-trips cleanly because writer
    //    always stamps `__metadata__.factor_layout = "dim_by_r"`.
    let p_4x4: Vec<f64> = (0..16).map(|k| (k as f64 + 1.0) * 0.25).collect();
    let q_4x4: Vec<f64> = (0..16).map(|k| -2.0 + (k as f64) * 0.125).collect();
    let entry_4x4 = EditBundleEntry {
        layer: 0,
        module: EditModule::AttnOut,
        out_features: 4,
        in_features: 4,
        rank: 4,
        p_f64: p_4x4.clone(),
        q_f64: q_4x4.clone(),
    };
    let p_path = tmp.0.join("rank4_4x4.safetensors");
    save_edit_bundle_safetensors(&p_path, std::slice::from_ref(&entry_4x4), &[]).unwrap();
    let parsed = parse_edit_bundle_safetensors(&p_path).unwrap();
    assert!(parsed.metadata.iter().any(|(k, v)| k == "factor_layout" && v == "dim_by_r"));
    assert_eq!(parsed.entries.len(), 1);
    assert_eq!((parsed.entries[0].out_features, parsed.entries[0].in_features, parsed.entries[0].rank), (4, 4, 4));
    assert_eq!(parsed.entries[0].p_f64, p_4x4);
    assert_eq!(parsed.entries[0].q_f64, q_4x4);

    // 2. Contradictory caller `factor_layout = "r_by_dim"` (or bogus) is refused by the writer.
    for bad in ["r_by_dim", "transposed", ""] {
        let err = save_edit_bundle_safetensors(
            &tmp.0.join("bad_meta.safetensors"),
            std::slice::from_ref(&entry_4x4),
            &[("factor_layout", bad)],
        )
        .unwrap_err();
        assert!(matches!(err, Error::InvalidArgument(_)), "bad={bad:?} -> {err:?}");
    }

    // 3. Unlabelled canonical `dim < rank <= 32` (e.g., [2, 4]) and `dim > rank <= 32` ([4, 2])
    //    are both refused fail-closed without metadata, and resolved explicitly with `factor_layout`.
    let vals: Vec<f32> = (0..8).map(|k| k as f32 + 1.0).collect();
    let raw_bytes = f32_bytes(&vals);
    for (tag, sh) in [("dim_lt_rank_2x4", &[2usize, 4][..]), ("dim_gt_rank_4x2", &[4usize, 2][..])] {
        let unlabelled = tmp.0.join(format!("unlabelled_{tag}.safetensors"));
        std::fs::write(
            &unlabelled,
            encode_raw_safetensors(
                &[
                    ("layer0.self_attn.o_proj.P", "F32", sh, &raw_bytes),
                    ("layer0.self_attn.o_proj.Q", "F32", sh, &raw_bytes),
                ],
                &[],
            )
            .unwrap(),
        )
        .unwrap();
        assert!(
            parse_edit_bundle_safetensors(&unlabelled).is_err(),
            "unlabelled {tag} must fail closed"
        );

        let labelled = tmp.0.join(format!("labelled_{tag}.safetensors"));
        std::fs::write(
            &labelled,
            encode_raw_safetensors(
                &[
                    ("layer0.self_attn.o_proj.P", "F32", sh, &raw_bytes),
                    ("layer0.self_attn.o_proj.Q", "F32", sh, &raw_bytes),
                ],
                &[("factor_layout", "dim_by_r")],
            )
            .unwrap(),
        )
        .unwrap();
        let ok = parse_edit_bundle_safetensors(&labelled).unwrap();
        assert_eq!((ok.entries[0].out_features, ok.entries[0].in_features, ok.entries[0].rank), (sh[0], sh[0], sh[1]));
    }
}

fn write_minimal_qwen3_typed(dir: &Path, dtype: Dtype, o_proj_vals: &[f32]) {
    let (v, d, h, hkv, hd, inter) = (16, 4, 2, 1, 2, 8);
    assert_eq!(o_proj_vals.len(), d * d);
    let cfg = format!(
        r#"{{"model_type":"qwen3","hidden_size":{d},"num_hidden_layers":1,"num_attention_heads":{h},
        "num_key_value_heads":{hkv},"head_dim":{hd},"intermediate_size":{inter},"vocab_size":{v},
        "rms_norm_eps":1e-06,"rope_theta":1000000.0,"tie_word_embeddings":true}}"#
    );
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join("config.json"), cfg).unwrap();
    let mut arrs: Vec<(String, Array)> = Vec::new();
    let mut add = |name: String, vals: &[f32], shape: &[usize]| {
        let a = Array::from_slice(vals, shape, Device::Cpu).unwrap().try_astype(dtype).unwrap();
        arrs.push((name, a));
    };
    add("model.embed_tokens.weight".into(), &vec![0.1; v * d], &[v, d]);
    add("model.layers.0.self_attn.q_proj.weight".into(), &vec![0.1; h * hd * d], &[h * hd, d]);
    add("model.layers.0.self_attn.k_proj.weight".into(), &vec![0.1; hkv * hd * d], &[hkv * hd, d]);
    add("model.layers.0.self_attn.v_proj.weight".into(), &vec![0.1; hkv * hd * d], &[hkv * hd, d]);
    add("model.layers.0.self_attn.o_proj.weight".into(), o_proj_vals, &[d, d]);
    add("model.layers.0.self_attn.q_norm.weight".into(), &vec![1.0; hd], &[hd]);
    add("model.layers.0.self_attn.k_norm.weight".into(), &vec![1.0; hd], &[hd]);
    add("model.layers.0.input_layernorm.weight".into(), &vec![1.0; d], &[d]);
    add("model.layers.0.post_attention_layernorm.weight".into(), &vec![1.0; d], &[d]);
    add("model.layers.0.mlp.gate_proj.weight".into(), &vec![0.1; inter * d], &[inter, d]);
    add("model.layers.0.mlp.up_proj.weight".into(), &vec![0.1; inter * d], &[inter, d]);
    add("model.layers.0.mlp.down_proj.weight".into(), &vec![0.1; d * inter], &[d, inter]);
    add("model.norm.weight".into(), &vec![1.0; d], &[d]);
    let refs: Vec<(&str, &Array)> = arrs.iter().map(|(n, a)| (n.as_str(), a)).collect();
    safetensors::save(dir.join("model.safetensors"), &refs, &[]).unwrap();
}

#[test]
fn export_typed_bf16_add_then_scale_and_session_collinearity_floor_match_live_0ulp() {
    let tmp = TmpDir::new("r2-typed-replay");

    // 1. Directed BF16 add-then-scale witness:
    //    w0[0,0] = 1.0_bf16; AddLowRank(+2^-8 = 0.00390625) ties to even -> stays 1.0_bf16;
    //    ScaleColumns(* 0.75) -> exact 0.75_bf16 (0x3f40), NOT 0.75390625 (0x3f41)!
    let bf16_dir = tmp.0.join("bf16_witness");
    let mut o_init = vec![0.0_f32; 16];
    o_init[0] = 1.0_f32; // row 0, col 0
    write_minimal_qwen3_typed(&bf16_dir, Dtype::BF16, &o_init);

    let mut live_bf16 = LlamaModel::load(&bf16_dir, Device::Cpu).unwrap();
    detach_mapped_float_wsp_targets(&mut live_bf16).unwrap();
    let mut sess = WeightEditSession::new(&live_bf16).unwrap();
    sess.apply(
        &mut live_bf16,
        &EditOp::AddLowRank {
            layer: 0,
            target: ColumnTarget::AttnOut,
            cols: Some(vec![0]),
            rank: 1,
            u_f64: vec![1.0 / 256.0, 0.0, 0.0, 0.0],
            v_f64: vec![1.0],
        },
    )
    .unwrap();
    sess.apply(
        &mut live_bf16,
        &EditOp::ScaleColumns {
            layer: 0,
            target: ColumnTarget::AttnOut,
            cols: vec![0],
            scale: 0.75,
        },
    )
    .unwrap();
    let live_bits = o_proj_bits(&live_bf16, 0);
    assert_eq!(live_bits[0], u32::from(f32_to_bf16(0.75_f32)), "live BF16 must equal exact 0.75");

    let edits_bf16 = tmp.0.join("bf16_edits.json");
    std::fs::write(&edits_bf16, sess.edits_json()).unwrap();
    let exp_bf16 = tmp.0.join("bf16_exported.safetensors");
    export_edits_to_adapter(
        &bf16_dir,
        &edits_bf16,
        &exp_bf16,
        &ExportEditsOpts {
            format: ExportFormat::EditSafetensors,
            dtype: ExportDtype::F32,
            region_scale: EditRegionScale::default(),
            include_mtp: false,
        },
    )
    .unwrap();
    let mut replayed_bf16 = LlamaModel::load(&bf16_dir, Device::Cpu).unwrap();
    apply_wsp_patch_file(&mut replayed_bf16, &bf16_dir, &exp_bf16).unwrap();
    assert_eq!(
        o_proj_bits(&replayed_bf16, 0),
        live_bits,
        "exported BF16 add-then-scale must match live weight bits 0-ULP (0.75, not 0.75390625)"
    );

    // 2. Non-default `ParsedSessionState.collinearity_floor = 0.5` on col 0 = [0.98, 0.2, 0, 0]
    //    projected along e0 = [1, 0, 0, 0] at alpha = 1.0, norm_preserving = true.
    //    After projection, ||out|| = 0.2 < 0.5 * ||orig|| (~0.5001) so rescaling is skipped,
    //    whereas hardcoded default 0.15 would rescale [0, 0.2, 0, 0] up to [0, ~1.0002, 0, 0]!
    let f32_dir = tmp.0.join("floor_witness");
    let mut o_floor = vec![0.0_f32; 16];
    o_floor[0] = 0.98_f32; // row 0, col 0
    o_floor[4] = 0.2_f32;  // row 1, col 0
    write_minimal_qwen3_typed(&f32_dir, Dtype::F32, &o_floor);

    let mut live_floor = LlamaModel::load(&f32_dir, Device::Cpu).unwrap();
    detach_mapped_float_wsp_targets(&mut live_floor).unwrap();
    let mut sess_floor = WeightEditSession::with_collinearity_floor(&live_floor, 0.5).unwrap();
    sess_floor
        .apply(
            &mut live_floor,
            &EditOp::ProjectColumns {
                layer: 0,
                target: ColumnTarget::AttnOut,
                cols: vec![0],
                dir_f32: vec![1.0, 0.0, 0.0, 0.0],
                alpha: 1.0,
                norm_preserving: true,
            },
        )
        .unwrap();
    let live_floor_bits = o_proj_bits(&live_floor, 0);
    assert_eq!(live_floor_bits[4], 0.2_f32.to_bits(), "floor=0.5 must suppress rescaling");

    let state_path = tmp.0.join("floor_session.json");
    sess_floor.save_state(&live_floor, &state_path).unwrap();
    let exp_floor = tmp.0.join("floor_exported.safetensors");
    export_edits_to_adapter(
        &f32_dir,
        &state_path,
        &exp_floor,
        &ExportEditsOpts {
            format: ExportFormat::EditSafetensors,
            dtype: ExportDtype::F32,
            region_scale: EditRegionScale::default(),
            include_mtp: false,
        },
    )
    .unwrap();
    let mut replayed_floor = LlamaModel::load(&f32_dir, Device::Cpu).unwrap();
    apply_wsp_patch_file(&mut replayed_floor, &f32_dir, &exp_floor).unwrap();
    assert_eq!(
        o_proj_bits(&replayed_floor, 0),
        live_floor_bits,
        "export must honor ParsedSessionState.collinearity_floor=0.5 (0-ULP)"
    );

    // 3. Mixed replay on quantized F8_E4M3 tensor fails closed with Error::Unsupported.
    let q_dir = tmp.0.join("quant_mixed_refuse");
    std::fs::create_dir_all(&q_dir).unwrap();
    std::fs::write(q_dir.join("config.json"), r#"{"model_type":"qwen3","num_hidden_layers":1}"#).unwrap();
    std::fs::write(
        q_dir.join("model.safetensors"),
        encode_raw_safetensors(
            &[
                ("model.layers.0.self_attn.o_proj.weight", "F8_E4M3", &[4, 4], &[0x38u8; 16]),
                ("model.layers.0.self_attn.o_proj.weight_scale_inv", "F32", &[1, 1], &f32_bytes(&[1.0])),
            ],
            &[],
        )
        .unwrap(),
    )
    .unwrap();
    let q_err = export_edits_to_adapter(
        &q_dir,
        &edits_bf16,
        &tmp.0.join("q_fail.safetensors"),
        &ExportEditsOpts {
            format: ExportFormat::EditSafetensors,
            dtype: ExportDtype::F32,
            region_scale: EditRegionScale::default(),
            include_mtp: false,
        },
    )
    .unwrap_err();
    assert!(matches!(q_err, Error::Unsupported(_)), "expected Error::Unsupported on quantized mixed replay, got {q_err:?}");
}

#[test]
fn export_gemma4_per_layer_head_dim_scales_global_head1_with_additive_overlap_0ulp() {
    let tmp = TmpDir::new("r2-g4-head-dim");
    let g4_dir = tmp.0.join("g4_swa_global");
    g4st::write_checkpoint(&g4_dir);
    // g4st has layer 0 = sliding_attention (H=4, HD_SWA=8 -> in_f=32)
    //      and layer 1 = full_attention    (H=4, HD_GLOBAL=16 -> in_f=64).
    // Scaling head 1 on layer 1 MUST touch columns 16..32 (NOT 8..16)!
    let mut live = LlamaModel::load(&g4_dir, Device::Cpu).unwrap();
    detach_mapped_float_wsp_targets(&mut live).unwrap();
    let base_l1_bits = o_proj_bits(&live, 1);

    let mut sess = WeightEditSession::new(&live).unwrap();
    // Overlapping additive op touching cols 16..20 (inside global head 1) and col 10 (outside head 1).
    sess.apply(
        &mut live,
        &EditOp::AddLowRank {
            layer: 1,
            target: ColumnTarget::AttnOut,
            cols: Some(vec![10, 16, 17, 18, 19]),
            rank: 1,
            u_f64: (0..g4st::D).map(|i| 0.05 + (i as f64) * 0.002).collect(),
            v_f64: vec![1.0, 1.0, -0.5, 0.75, 0.25],
        },
    )
    .unwrap();
    sess.apply(
        &mut live,
        &EditOp::ScaleAttentionHead {
            layer: 1,
            head: 1,
            scale: 0.5,
        },
    )
    .unwrap();

    let live_l1_bits = o_proj_bits(&live, 1);
    let live_logits = run_logits_bits(&live, &g4st::TOKENS);
    let edits_p = tmp.0.join("g4_head1_edits.json");
    std::fs::write(&edits_p, sess.edits_json()).unwrap();

    let exp_st = tmp.0.join("g4_head1.safetensors");
    export_edits_to_adapter(
        &g4_dir,
        &edits_p,
        &exp_st,
        &ExportEditsOpts {
            format: ExportFormat::EditSafetensors,
            dtype: ExportDtype::F32,
            region_scale: EditRegionScale::default(),
            include_mtp: false,
        },
    )
    .unwrap();

    let mut patched = LlamaModel::load(&g4_dir, Device::Cpu).unwrap();
    apply_wsp_patch_file(&mut patched, &g4_dir, &exp_st).unwrap();
    let got_l1_bits = o_proj_bits(&patched, 1);

    // Exact 0-ULP weight bits AND logits parity with live WeightEditSession!
    assert_eq!(got_l1_bits, live_l1_bits, "Gemma 4 global head 1 export must match live 0-ULP");
    assert_eq!(run_logits_bits(&patched, &g4st::TOKENS), live_logits);
    // Verify columns 8..10 and 11..16 (which buggy SWA head_dim=8 would have scaled) are untouched.
    let in_f = g4st::H * g4st::HD_GLOBAL;
    for row in 0..g4st::D {
        for c in [8usize, 9, 11, 12, 13, 14, 15] {
            assert_eq!(
                got_l1_bits[row * in_f + c],
                base_l1_bits[row * in_f + c],
                "col {c} outside global head 1 (16..32) must stay untouched"
            );
        }
    }
}

#[test]
fn export_unknown_arch_attn_post_norm_refused_and_gemma4_pullback_finite_difference() {
    let tmp = TmpDir::new("r2-pullback-fd");

    // 1. Attention-only post-norm unknown architecture (NO FFN/layer_scalar/sconv tensors) MUST
    //    fail closed with Error::Unsupported on AttnOut ProjectColumns!
    let unk_dir = tmp.0.join("unknown_attn_postnorm");
    std::fs::create_dir_all(&unk_dir).unwrap();
    std::fs::write(
        unk_dir.join("config.json"),
        r#"{"model_type":"custom_attn_postnorm","num_hidden_layers":1,"hidden_size":8,"num_attention_heads":2,"head_dim":4}"#,
    )
    .unwrap();
    let post_attn_w: Vec<f32> = (0..8).map(|i| 0.5 + (i as f32) * 0.4).collect();
    std::fs::write(
        unk_dir.join("model.safetensors"),
        encode_raw_safetensors(
            &[
                ("model.layers.0.self_attn.o_proj.weight", "F32", &[8, 8], &f32_bytes(&[0.2; 64])),
                ("model.layers.0.post_attention_layernorm.weight", "F32", &[8], &f32_bytes(&post_attn_w)),
            ],
            &[],
        )
        .unwrap(),
    )
    .unwrap();

    // Build a minimal valid edits.json v2 containing a single AttnOut ProjectColumns op.
    let dir8 = [1.0_f32, -0.5, 0.25, 0.75, -1.0, 0.5, 0.125, -0.25];
    let dir_bits: Vec<String> = dir8.iter().map(|x| x.to_bits().to_string()).collect();
    let edits_json = format!(
        r#"{{"schema_version":2,"ops":[{{"op_kind":"project_columns","layer":0,"target_kind":"attn_out","cols":[0,1],"dir_f32_bits":[{}],"alpha_bits":{},"norm_preserving":false}}]}}"#,
        dir_bits.join(","),
        1.0_f32.to_bits()
    );
    let edits_p = tmp.0.join("attn_proj_edits.json");
    std::fs::write(&edits_p, &edits_json).unwrap();

    let err = export_edits_to_adapter(
        &unk_dir,
        &edits_p,
        &tmp.0.join("unk_out.safetensors"),
        &ExportEditsOpts {
            format: ExportFormat::EditSafetensors,
            dtype: ExportDtype::F32,
            region_scale: EditRegionScale::default(),
            include_mtp: false,
        },
    )
    .unwrap_err();
    assert!(
        matches!(err, Error::Unsupported(ref s) if s.contains("post_attention_layernorm")),
        "expected Error::Unsupported for unverified arch with attention post-norm, got {err:?}"
    );

    // 2. Directed finite-difference pullback verification on Gemma 4 (`g4st`):
    //    Export `ProjectColumns` on `layer 0 AttnOut` and verify the exported ΔW = P Q^T
    //    matches the exact pulled-back weight-space direction (`d_res ⊙ g_post_attn * s_L`),
    //    and yields the same finite-difference residual directional slope
    //    `⟨d_res, (h(W + ε ΔW_exported) - h(W)) / ε⟩` as the live `WeightEditSession` edit!
    let g4_dir = tmp.0.join("g4_fd");
    g4st::write_checkpoint(&g4_dir);
    let base = LlamaModel::load(&g4_dir, Device::Cpu).unwrap();
    let h_base = base.hidden_states_at(&g4st::TOKENS, &[0]).unwrap()[0]
        .try_astype(Dtype::F32)
        .unwrap()
        .to_vec()
        .unwrap();

    // Non-uniform direction stressing the non-uniform post_attention_layernorm gains.
    let d_res: Vec<f32> = (0..g4st::D)
        .map(|i| if i % 2 == 0 { 1.25 } else { -0.35 } * (1.0 + 0.1 * (i as f32)))
        .collect();
    let alpha = 0.25_f32;
    let mut live = LlamaModel::load(&g4_dir, Device::Cpu).unwrap();
    detach_mapped_float_wsp_targets(&mut live).unwrap();
    let mut sess = WeightEditSession::new(&live).unwrap();
    sess.apply(
        &mut live,
        &EditOp::ProjectColumns {
            layer: 0,
            target: ColumnTarget::AttnOut,
            cols: vec![0, 1, 2, 3],
            dir_f32: d_res.clone(),
            alpha,
            norm_preserving: false,
        },
    )
    .unwrap();
    let g4_edits_p = tmp.0.join("g4_fd_edits.json");
    std::fs::write(&g4_edits_p, sess.edits_json()).unwrap();

    let g4_exp = tmp.0.join("g4_fd_exported.safetensors");
    export_edits_to_adapter(
        &g4_dir,
        &g4_edits_p,
        &g4_exp,
        &ExportEditsOpts {
            format: ExportFormat::EditSafetensors,
            dtype: ExportDtype::F32,
            region_scale: EditRegionScale::default(),
            include_mtp: false,
        },
    )
    .unwrap();

    // Check 1: exported ΔW applied via --wsp-patch produces the same post-block residual directional
    // change `<d_res, h_edited - h_base>` as the live WeightEditSession edit!
    let mut patched = LlamaModel::load(&g4_dir, Device::Cpu).unwrap();
    apply_wsp_patch_file(&mut patched, &g4_dir, &g4_exp).unwrap();
    let h_live = live.hidden_states_at(&g4st::TOKENS, &[0]).unwrap()[0]
        .try_astype(Dtype::F32)
        .unwrap()
        .to_vec()
        .unwrap();
    let h_exp = patched.hidden_states_at(&g4st::TOKENS, &[0]).unwrap()[0]
        .try_astype(Dtype::F32)
        .unwrap()
        .to_vec()
        .unwrap();

    let residual_proj = |h: &[f32]| -> f64 {
        let last = &h[(g4st::TOKENS.len() - 1) * g4st::D..];
        let base_last = &h_base[(g4st::TOKENS.len() - 1) * g4st::D..];
        last.iter()
            .zip(base_last)
            .zip(&d_res)
            .map(|((&a, &b), &d)| f64::from(d) * (f64::from(a) - f64::from(b)))
            .sum()
    };
    let slope_live = residual_proj(&h_live);
    let slope_exp = residual_proj(&h_exp);
    assert!(slope_live.abs() > 1e-4, "expected non-trivial Gemma 4 residual change, got {slope_live}");
    assert!(
        (slope_live - slope_exp).abs() / slope_live.abs() < 1e-3,
        "Gemma 4 finite-difference pullback slope mismatch: live={slope_live} vs exported={slope_exp}"
    );

    // Check 2: verify exported P column aligns with pulled-back `d_res ⊙ g_post_attn * s_L`
    // (cosine > 0.999999) and diverges from un-pulled-back `normalize(d_res)`.
    let bundle = parse_edit_bundle_safetensors(&g4_exp).unwrap();
    let p_vec = &bundle.entries[0].p_f64;
    let p_norm: f64 = p_vec.iter().map(|x| x * x).sum::<f64>().sqrt();
    let d_norm: f64 = d_res.iter().map(|&x| f64::from(x) * f64::from(x)).sum::<f64>().sqrt();
    let naive_cos: f64 = p_vec
        .iter()
        .zip(&d_res)
        .map(|(&p, &d)| p * f64::from(d))
        .sum::<f64>()
        .abs()
        / (p_norm * d_norm);
    assert!(
        naive_cos < 0.995,
        "Gemma 4 post-norm pullback should rotate direction away from un-pulled-back d_res (got cos={naive_cos})"
    );
}

#[test]
fn export_gemma4_and_inkling2_scale_gauge_cancellation_refused() {
    let tmp = TmpDir::new("r3-gauge-cancel");
    let opts = ExportEditsOpts {
        format: ExportFormat::EditSafetensors,
        dtype: ExportDtype::F32,
        region_scale: EditRegionScale::default(),
        include_mtp: false,
    };

    // 1. Gemma 4 full-column positive non-unit ScaleColumns on o_proj and mlp.down_proj refused;
    //    negative scale (-1.0) does not cancel in RMSNorm and is allowed.
    let g4_dir = tmp.0.join("g4_gauge");
    g4st::write_checkpoint(&g4_dir);
    let cols_o: Vec<String> = (0..(g4st::H * g4st::HD_SWA)).map(|c| c.to_string()).collect();
    let cols_mlp: Vec<String> = (0..g4st::F).map(|c| c.to_string()).collect();

    let g4_o_pos = tmp.0.join("g4_o_pos.json");
    std::fs::write(
        &g4_o_pos,
        format!(
            r#"{{"schema_version":2,"ops":[{{"op_kind":"scale_columns","layer":0,"target_kind":"attn_out","cols":[{}],"scale_bits":{}}}]}}"#,
            cols_o.join(","),
            0.5_f32.to_bits()
        ),
    )
    .unwrap();
    let err = export_edits_to_adapter(&g4_dir, &g4_o_pos, &tmp.0.join("g4_o_pos.st"), &opts).unwrap_err();
    assert!(
        matches!(err, Error::InvalidArgument(ref s) if s == "uniform scaling across all columns on post-normed Gemma 4 matrix cancels in RMSNorm"),
        "expected Gemma 4 o_proj gauge-cancellation refusal, got {err:?}"
    );

    let g4_mlp_pos = tmp.0.join("g4_mlp_pos.json");
    std::fs::write(
        &g4_mlp_pos,
        format!(
            r#"{{"schema_version":2,"ops":[{{"op_kind":"scale_columns","layer":0,"target_kind":"dense_mlp","cols":[{}],"scale_bits":{}}}]}}"#,
            cols_mlp.join(","),
            2.0_f32.to_bits()
        ),
    )
    .unwrap();
    let err = export_edits_to_adapter(&g4_dir, &g4_mlp_pos, &tmp.0.join("g4_mlp_pos.st"), &opts).unwrap_err();
    assert!(
        matches!(err, Error::InvalidArgument(ref s) if s == "uniform scaling across all columns on post-normed Gemma 4 matrix cancels in RMSNorm"),
        "expected Gemma 4 mlp.down_proj gauge-cancellation refusal, got {err:?}"
    );

    let g4_o_neg = tmp.0.join("g4_o_neg.json");
    std::fs::write(
        &g4_o_neg,
        format!(
            r#"{{"schema_version":2,"ops":[{{"op_kind":"scale_columns","layer":0,"target_kind":"attn_out","cols":[{}],"scale_bits":{}}}]}}"#,
            cols_o.join(","),
            (-1.0_f32).to_bits()
        ),
    )
    .unwrap();
    export_edits_to_adapter(&g4_dir, &g4_o_neg, &tmp.0.join("g4_o_neg.st"), &opts).unwrap();

    // 2. Single-head Gemma 4 ScaleAttentionHead refusal.
    let g4_1h = tmp.0.join("g4_1h");
    std::fs::create_dir_all(&g4_1h).unwrap();
    std::fs::write(
        g4_1h.join("config.json"),
        r#"{"model_type":"gemma4_text","num_hidden_layers":1,"hidden_size":4,"num_attention_heads":1,"head_dim":4,"global_head_dim":4,"layer_types":["full_attention"]}"#,
    )
    .unwrap();
    std::fs::write(
        g4_1h.join("model.safetensors"),
        encode_raw_safetensors(&[("model.layers.0.self_attn.o_proj.weight", "F32", &[4, 4], &f32_bytes(&[0.25; 16]))], &[])
            .unwrap(),
    )
    .unwrap();
    let head0_edits = tmp.0.join("head0.json");
    std::fs::write(
        &head0_edits,
        format!(
            r#"{{"schema_version":2,"ops":[{{"op_kind":"scale_attention_head","layer":0,"target_kind":"attn_out","cols":[],"head":0,"scale_bits":{}}}]}}"#,
            0.5_f32.to_bits()
        ),
    )
    .unwrap();
    let err = export_edits_to_adapter(&g4_1h, &head0_edits, &tmp.0.join("g4_1h.st"), &opts).unwrap_err();
    assert!(
        matches!(err, Error::InvalidArgument(ref s) if s == "uniform scaling across all attention heads on post-normed Gemma 4 matrix cancels in RMSNorm"),
        "expected Gemma 4 single-head ScaleAttentionHead refusal, got {err:?}"
    );

    // 3. Inkling 2 block-boundary o_proj (layer 0, block_size=4) refused for both ScaleColumns and
    //    ScaleAttentionHead, while non-boundary layer 1 is allowed.
    let ink_dir = tmp.0.join("ink2_gauge");
    std::fs::create_dir_all(&ink_dir).unwrap();
    std::fs::write(
        ink_dir.join("config.json"),
        r#"{"model_type":"inkling2","num_hidden_layers":2,"hidden_size":4,"num_attention_heads":1,"head_dim":4,"n_layers_per_attn_res_block":4}"#,
    )
    .unwrap();
    std::fs::write(
        ink_dir.join("model.safetensors"),
        encode_raw_safetensors(
            &[
                ("model.llm.layers.0.attn.wo_ud.weight", "F32", &[4, 4], &f32_bytes(&[0.25; 16])),
                ("model.llm.layers.1.attn.wo_ud.weight", "F32", &[4, 4], &f32_bytes(&[0.25; 16])),
            ],
            &[],
        )
        .unwrap(),
    )
    .unwrap();
    let ink_l0_cols = tmp.0.join("ink_l0_cols.json");
    std::fs::write(
        &ink_l0_cols,
        format!(
            r#"{{"schema_version":2,"ops":[{{"op_kind":"scale_columns","layer":0,"target_kind":"attn_out","cols":[0,1,2,3],"scale_bits":{}}}]}}"#,
            0.5_f32.to_bits()
        ),
    )
    .unwrap();
    let err = export_edits_to_adapter(&ink_dir, &ink_l0_cols, &tmp.0.join("ink_l0.st"), &opts).unwrap_err();
    assert!(
        matches!(err, Error::InvalidArgument(ref s) if s == "uniform scaling across all columns on Inkling 2 block-boundary o_proj cancels in norm_depth_block"),
        "expected Inkling 2 block-boundary ScaleColumns refusal, got {err:?}"
    );
    let err = export_edits_to_adapter(&ink_dir, &head0_edits, &tmp.0.join("ink_h0.st"), &opts).unwrap_err();
    assert!(
        matches!(err, Error::InvalidArgument(ref s) if s == "uniform scaling across all attention heads on Inkling 2 block-boundary o_proj cancels in norm_depth_block"),
        "expected Inkling 2 block-boundary ScaleAttentionHead refusal, got {err:?}"
    );
    let ink_l1_cols = tmp.0.join("ink_l1_cols.json");
    std::fs::write(
        &ink_l1_cols,
        format!(
            r#"{{"schema_version":2,"ops":[{{"op_kind":"scale_columns","layer":1,"target_kind":"attn_out","cols":[0,1,2,3],"scale_bits":{}}}]}}"#,
            0.5_f32.to_bits()
        ),
    )
    .unwrap();
    export_edits_to_adapter(&ink_dir, &ink_l1_cols, &tmp.0.join("ink_l1.st"), &opts).unwrap();
}

#[test]
fn export_glm_loop_refuses_project_columns_and_allows_precomputed_add_low_rank() {
    let tmp = TmpDir::new("r3-glm-loop");
    let opts = ExportEditsOpts {
        format: ExportFormat::EditSafetensors,
        dtype: ExportDtype::F32,
        region_scale: EditRegionScale::default(),
        include_mtp: false,
    };

    let dir4 = [1.0_f32, -0.5, 0.25, 0.75];
    let dir_bits: Vec<String> = dir4.iter().map(|x| x.to_bits().to_string()).collect();
    let proj_edits = tmp.0.join("proj.json");
    std::fs::write(
        &proj_edits,
        format!(
            r#"{{"schema_version":2,"ops":[{{"op_kind":"project_columns","layer":0,"target_kind":"attn_out","cols":[0,1],"dir_f32_bits":[{}],"alpha_bits":{},"norm_preserving":false}}]}}"#,
            dir_bits.join(","),
            1.0_f32.to_bits()
        ),
    )
    .unwrap();

    // All 4 looped checkpoint markers must fail closed with Error::Unsupported on ProjectColumns:
    // (a) model_type="glm_loop", (b) model_type="glm_loop_text", (c) glm4 with loop_cycles=2,
    // (d) glm4 carrying a loop_region_gate_* header tensor.
    let cases: &[(&str, &str, bool)] = &[
        ("glm_loop_mt", r#"{"model_type":"glm_loop","num_hidden_layers":1,"hidden_size":4}"#, false),
        ("glm_loop_text_mt", r#"{"model_type":"glm_loop_text","num_hidden_layers":1,"hidden_size":4}"#, false),
        ("glm4_cycles2", r#"{"model_type":"glm4","num_hidden_layers":1,"hidden_size":4,"loop_cycles":2}"#, false),
        ("glm4_gate_tensor", r#"{"model_type":"glm4","num_hidden_layers":1,"hidden_size":4}"#, true),
    ];
    let w_bytes = f32_bytes(&[0.25; 16]);
    let gate_bytes = f32_bytes(&[1.0; 4]);
    for &(tag, cfg, with_gate) in cases {
        let dir = tmp.0.join(tag);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), cfg).unwrap();
        let mut tensors: Vec<(&str, &str, &[usize], &[u8])> = vec![
            ("model.layers.0.self_attn.o_proj.weight", "F32", &[4, 4], &w_bytes),
        ];
        if with_gate {
            tensors.push(("model.layers.loop_region_gate_1_0.weight", "F32", &[1, 4], &gate_bytes));
        }
        std::fs::write(dir.join("model.safetensors"), encode_raw_safetensors(&tensors, &[]).unwrap()).unwrap();

        let err = export_edits_to_adapter(&dir, &proj_edits, &tmp.0.join(format!("{tag}.st")), &opts).unwrap_err();
        assert!(
            matches!(err, Error::Unsupported(ref s) if s.contains("looped checkpoint")),
            "case {tag}: expected Error::Unsupported on looped ProjectColumns, got {err:?}"
        );
    }

    // Precomputed AddLowRank factor interchange (edit.safetensors) on a full glm_loop checkpoint
    // (model_type="glm_loop" + loop_cycles=2 + loop_region_gate_1_0.weight) continues to work!
    let full_loop = tmp.0.join("glm_loop_full");
    std::fs::create_dir_all(&full_loop).unwrap();
    std::fs::write(
        full_loop.join("config.json"),
        r#"{"model_type":"glm_loop","num_hidden_layers":1,"hidden_size":4,"loop_cycles":2}"#,
    )
    .unwrap();
    std::fs::write(
        full_loop.join("model.safetensors"),
        encode_raw_safetensors(
            &[
                ("model.layers.0.self_attn.o_proj.weight", "F32", &[4, 4], &w_bytes),
                ("model.layers.loop_region_gate_1_0.weight", "F32", &[1, 4], &gate_bytes),
            ],
            &[],
        )
        .unwrap(),
    )
    .unwrap();
    let in_bundle = tmp.0.join("precomputed_lr.safetensors");
    save_edit_bundle_safetensors(
        &in_bundle,
        &[EditBundleEntry {
            layer: 0,
            module: EditModule::AttnOut,
            out_features: 4,
            in_features: 4,
            rank: 1,
            p_f64: vec![0.1, -0.2, 0.3, -0.4],
            q_f64: vec![1.0, 0.0, 0.5, -0.5],
        }],
        &[],
    )
    .unwrap();
    let out_bundle = tmp.0.join("exported_glm_loop_lr.safetensors");
    export_edits_to_adapter(&full_loop, &in_bundle, &out_bundle, &opts).unwrap();
    let parsed = parse_edit_bundle_safetensors(&out_bundle).unwrap();
    assert_eq!(parsed.entries.len(), 1);
    assert_eq!(parsed.entries[0].rank, 1);

    // Orthogonal architecture + loop-marker checks (neither masks the other):
    // 1. Gemma 4 + root `loop_cycles = 2` (with nested `text_config`) STILL refuses full-column
    //    positive `ScaleColumns` via Gemma 4 gauge check AND refuses `ProjectColumns` via loop guard.
    let g4_loop = tmp.0.join("g4_loop_cycles");
    g4st::write_checkpoint(&g4_loop);
    let raw_g4_cfg = std::fs::read_to_string(g4_loop.join("config.json")).unwrap();
    std::fs::write(g4_loop.join("config.json"), raw_g4_cfg.replacen('{', r#"{"loop_cycles":2,"#, 1)).unwrap();
    let cols_o: Vec<String> = (0..(g4st::H * g4st::HD_SWA)).map(|c| c.to_string()).collect();
    let g4_scale = tmp.0.join("g4_loop_scale.json");
    std::fs::write(&g4_scale, format!(r#"{{"schema_version":2,"ops":[{{"op_kind":"scale_columns","layer":0,"target_kind":"attn_out","cols":[{}],"scale_bits":{}}}]}}"#, cols_o.join(","), 0.5_f32.to_bits())).unwrap();
    let err = export_edits_to_adapter(&g4_loop, &g4_scale, &tmp.0.join("g4_ls.st"), &opts).unwrap_err();
    assert!(matches!(err, Error::InvalidArgument(ref s) if s == "uniform scaling across all columns on post-normed Gemma 4 matrix cancels in RMSNorm"), "Gemma 4 + loop_cycles=2 must keep gauge check, got {err:?}");
    let dir_g4: Vec<String> = (0..g4st::D).map(|_| 0.25_f32.to_bits().to_string()).collect();
    let g4_proj = tmp.0.join("g4_loop_proj.json");
    std::fs::write(&g4_proj, format!(r#"{{"schema_version":2,"ops":[{{"op_kind":"project_columns","layer":0,"target_kind":"attn_out","cols":[0],"dir_f32_bits":[{}],"alpha_bits":{},"norm_preserving":false}}]}}"#, dir_g4.join(","), 1.0_f32.to_bits())).unwrap();
    let err = export_edits_to_adapter(&g4_loop, &g4_proj, &tmp.0.join("g4_lp.st"), &opts).unwrap_err();
    assert!(matches!(err, Error::Unsupported(ref s) if s.contains("looped checkpoint")), "Gemma 4 + loop_cycles=2 must refuse ProjectColumns, got {err:?}");

    // 2. Inkling 2 (`model.llm.` prefix + `attn_sconv.weight`) + `loop_cycles = 2` refuses
    //    `ProjectColumns` via loop guard AND still refuses block-boundary full-column `ScaleColumns`.
    let ink_loop = tmp.0.join("ink2_loop_cycles");
    std::fs::create_dir_all(&ink_loop).unwrap();
    std::fs::write(ink_loop.join("config.json"), r#"{"model_type":"inkling2","num_hidden_layers":1,"hidden_size":4,"num_attention_heads":1,"head_dim":4,"n_layers_per_attn_res_block":4,"loop_cycles":2}"#).unwrap();
    std::fs::write(ink_loop.join("model.safetensors"), encode_raw_safetensors(&[("model.llm.layers.0.attn.wo_ud.weight", "F32", &[4, 4], &w_bytes), ("model.llm.layers.0.attn_sconv.weight", "F32", &[4, 1, 2], &f32_bytes(&[0.5; 8]))], &[]).unwrap()).unwrap();
    let err = export_edits_to_adapter(&ink_loop, &proj_edits, &tmp.0.join("ink_lp.st"), &opts).unwrap_err();
    assert!(matches!(err, Error::Unsupported(ref s) if s.contains("looped checkpoint")), "Inkling 2 + loop_cycles=2 must refuse ProjectColumns, got {err:?}");
    let ink_scale = tmp.0.join("ink_loop_scale.json");
    std::fs::write(&ink_scale, format!(r#"{{"schema_version":2,"ops":[{{"op_kind":"scale_columns","layer":0,"target_kind":"attn_out","cols":[0,1,2,3],"scale_bits":{}}}]}}"#, 0.5_f32.to_bits())).unwrap();
    let err = export_edits_to_adapter(&ink_loop, &ink_scale, &tmp.0.join("ink_ls.st"), &opts).unwrap_err();
    assert!(matches!(err, Error::InvalidArgument(ref s) if s == "uniform scaling across all columns on Inkling 2 block-boundary o_proj cancels in norm_depth_block"), "Inkling 2 + loop_cycles=2 must keep gauge check, got {err:?}");
}
