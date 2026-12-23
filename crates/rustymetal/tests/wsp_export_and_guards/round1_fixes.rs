//! Round-1 Fix Packet regressions for `wsp-mxfp8-feedback-and-edit-bundle`:
//! 1. `export_edits_to_adapter` destination overwrite guards (`--out == --model`, `--out == --edits`,
//!    and `--out` inside `--model` dir across `peft`, `gguf-lora`, and `edit-safetensors`).
//! 2. `WeightEditSession::apply_edit_bundle` Inkling 2 `num_layers` resolution + rollback-failure
//!    escalation (`Error::Internal`, `wsp_mutated = true`, `wsp_patch_digest = None`, epoch bump).
//! 3. On-disk BF16-sidecar pre-quantized scale parity + ragged `[192, 192]` FP8 `[128, 128]` block
//!    geometry from `config.json` `quantization_config.weight_block_size` (and fail-closed refusals).
//! 4. `ProjectColumns` export weight-space pullback (`effective_dir_f64`) on synthetic Gemma 4
//!    post-norm + `layer_scalar` checkpoint (exported vs live parity + unrecognized pullback refusal).
//! 5. Exact source-order composition on mixed additive + column ops touching the same `(layer, module)`
//!    (add-then-scale vs scale-then-add, plus full-width `AddLowRank` followed by `ScaleColumns`).
//! 6. `rustymetal wsp apply-edits` exit-2 refusal of bundle-only flags with JSON `--edits` and
//!    fail-fast refusal of `session_state.json` onto `.gguf` BEFORE model load.

use super::{TmpDir, bf16_bytes, f32_bytes, g4st, write_synth_dense_model};
use reference::dtype::Dtype;
use reference::fp::{bf16_to_f32, f32_to_bf16};
use reference::mxfp8::{decode_e4m3fn, encode_e4m3fn_rne_saturating};
use reference::rng::Rng;
use rustymetal::gguf::{GgmlType, Value};
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use rustymetal::lora::LoraAdapter;
use rustymetal::nn::LlamaModel;
use rustymetal::safetensors::{SafeTensors, encode_raw_safetensors};
use rustymetal::wsp::{
    ColumnTarget, EditBundle, EditBundleEntry, EditModule, EditOp, EditRegionScale, ExportDtype,
    ExportEditsOpts, ExportFormat, PatchEditBundleOpts, WeightEditSession,
    apply_wsp_patch_file, detach_mapped_float_wsp_targets, export_edits_to_adapter,
    parse_edit_bundle_safetensors, patch_safetensors_dir_from_edit_bundle,
    save_edit_bundle_safetensors,
};
use rustymetal::{Device, Error};
use std::path::Path;
use std::process::Command;

fn run_logits(m: &LlamaModel, prompt: &[u32]) -> Vec<f32> {
    let mut c = m.new_cache();
    m.forward(prompt, &mut c, false)
        .unwrap()
        .try_astype(Dtype::F32)
        .unwrap()
        .to_vec()
        .unwrap()
}

#[test]
fn export_refuses_in_place_clobber_of_model_edits_and_paths_inside_model_dir() {
    let tmp = TmpDir::new("export-guards");
    let model_dir = tmp.0.join("base_model");
    write_synth_dense_model(&model_dir, 0x1010_2020, 2);

    let bundle_path = tmp.0.join("edit.safetensors");
    save_edit_bundle_safetensors(
        &bundle_path,
        &[EditBundleEntry {
            layer: 0,
            module: EditModule::AttnOut,
            out_features: 16,
            in_features: 16,
            rank: 1,
            p_f64: vec![0.1; 16],
            q_f64: vec![1.0; 16],
        }],
        &[],
    )
    .unwrap();
    let orig_bundle_bytes = std::fs::read(&bundle_path).unwrap();
    let orig_model_st_bytes = std::fs::read(model_dir.join("model.safetensors")).unwrap();

    // Base GGUF for --out == --model check on GgufLora.
    let gguf_base = tmp.0.join("base.gguf");
    {
        let md = vec![
            ("general.architecture".to_string(), Value::String("qwen3".into())),
            ("qwen3.block_count".to_string(), Value::U32(2)),
            ("qwen3.embedding_length".to_string(), Value::U32(16)),
            ("qwen3.attention.head_count".to_string(), Value::U32(4)),
            ("qwen3.attention.key_length".to_string(), Value::U32(4)),
        ];
        let specs = vec![TensorSpec {
            name: "blk.0.attn_output.weight".into(),
            ty: GgmlType::F32,
            dims: vec![16, 16],
        }];
        let mut w = GgufWriter::new(std::fs::File::create(&gguf_base).unwrap(), &md, specs).unwrap();
        w.write_tensor(&f32_bytes(&[0.25; 16 * 16])).unwrap();
        w.finish().unwrap();
    }
    let orig_gguf_bytes = std::fs::read(&gguf_base).unwrap();

    let opts = |format: ExportFormat| ExportEditsOpts {
        format,
        dtype: ExportDtype::F32,
        region_scale: EditRegionScale::default(),
        include_mtp: false,
    };

    // 1. --out == --model (GGUF file and safetensors dir).
    assert!(export_edits_to_adapter(&gguf_base, &bundle_path, &gguf_base, &opts(ExportFormat::GgufLora)).is_err());
    assert!(export_edits_to_adapter(&model_dir, &bundle_path, &model_dir, &opts(ExportFormat::Peft)).is_err());

    // 2. --out == --edits (EditSafetensors, GgufLora, Peft).
    assert!(export_edits_to_adapter(&model_dir, &bundle_path, &bundle_path, &opts(ExportFormat::EditSafetensors)).is_err());
    assert!(export_edits_to_adapter(&gguf_base, &bundle_path, &bundle_path, &opts(ExportFormat::GgufLora)).is_err());
    assert!(export_edits_to_adapter(&model_dir, &bundle_path, &bundle_path, &opts(ExportFormat::Peft)).is_err());

    // 3. --out resolving inside --model dir (existing weight file, nested file, nested PEFT dir).
    assert!(
        export_edits_to_adapter(
            &model_dir,
            &bundle_path,
            &model_dir.join("model.safetensors"),
            &opts(ExportFormat::EditSafetensors)
        )
        .is_err()
    );
    assert!(
        export_edits_to_adapter(
            &model_dir,
            &bundle_path,
            &model_dir.join("nested/lora.gguf"),
            &opts(ExportFormat::GgufLora)
        )
        .is_err()
    );
    assert!(
        export_edits_to_adapter(
            &model_dir,
            &bundle_path,
            &model_dir.join("peft_sub"),
            &opts(ExportFormat::Peft)
        )
        .is_err()
    );

    // Every input file must remain byte-for-byte untouched.
    assert_eq!(std::fs::read(&bundle_path).unwrap(), orig_bundle_bytes);
    assert_eq!(std::fs::read(model_dir.join("model.safetensors")).unwrap(), orig_model_st_bytes);
    assert_eq!(std::fs::read(&gguf_base).unwrap(), orig_gguf_bytes);
}

fn write_tiny_pure_bf16_inkling2(dir: &Path) {
    std::fs::create_dir_all(dir).unwrap();
    let (d, h, hkv, hd, d_rel, rel_ext, swa_w, k_conv) = (32, 2, 1, 16, 4, 8, 8, 4);
    let (q_dim, kv_dim, rel_dim) = (h * hd, hkv * hd, h * d_rel);
    let (e, im, vocab, vocab_unpad, gate_rank) = (2, 32, 32, 28, 4);
    let cfg = format!(
        r#"{{
  "model_type": "inkling2_loop",
  "architectures": ["Inkling2LoopForConditionalGeneration"],
  "text_config": {{
    "model_type": "inkling2_loop_text",
    "model_max_length": 1024,
    "hidden_size": {d},
    "num_hidden_layers": 2,
    "vocab_size": {vocab},
    "unpadded_vocab_size": {vocab_unpad},
    "num_attention_heads": {h},
    "num_key_value_heads": {hkv},
    "head_dim": {hd},
    "swa_head_dim": {hd},
    "swa_num_attention_heads": {h},
    "swa_num_key_value_heads": {hkv},
    "d_rel": {d_rel},
    "rel_extent": {rel_ext},
    "sliding_window_size": {swa_w},
    "q_bias": false,
    "o_bias": false,
    "log_scaling_n_floor": 16,
    "log_scaling_alpha": 0.1,
    "rms_norm_eps": 1e-6,
    "use_value_norm_no_gamma": true,
    "qk_l2_clip_threshold": 16.0,
    "rel_l2_clip_threshold": 8.0,
    "local_layer_ids": [0],
    "sconv_kernel_size": {k_conv},
    "final_logit_softcapping": 30.0,
    "n_layers_per_attn_res_block": 1,
    "attn_res_normalize_values": true,
    "n_routed_experts": {e},
    "num_experts_per_tok": 1,
    "n_shared_experts": 0,
    "intermediate_size": {im},
    "mlp_gate_softcap": 4.0,
    "mlp_up_softcap": 25.0,
    "route_scale": 1.0,
    "loop_config": {{"core_start": 1, "core_end": 2, "num_passes": 2, "gate_rank": {gate_rank}, "is_varloop": false}}
  }}
}}"#
    );
    std::fs::write(dir.join("config.json"), cfg).unwrap();

    let mut rng = Rng::new(0x14c1_1420);
    let mut owned: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
    let mut add = |name: String, is_bf16: bool, shape: Vec<usize>, center: f32| {
        let n: usize = shape.iter().product();
        let (dt, bytes) = if is_bf16 {
            let vals: Vec<f32> = (0..n).map(|_| rng.uniform(-0.2, 0.2)).collect();
            ("BF16", bf16_bytes(&vals))
        } else {
            let vals: Vec<f32> = (0..n).map(|_| center + rng.uniform(-0.1, 0.1)).collect();
            ("F32", f32_bytes(&vals))
        };
        owned.push((name, dt, shape, bytes));
    };

    let p = "model.llm.";
    add(format!("{p}embed.weight"), true, vec![vocab, d], 0.0);
    add(format!("{p}embed_norm.weight"), false, vec![d], 1.0);
    add(format!("{p}norm.weight"), false, vec![d], 1.0);
    add(format!("{p}attn_res.output_query"), false, vec![1, d], 0.0);
    add(format!("{p}unembed.weight"), true, vec![vocab, d], 0.0);
    for i in 0..2usize {
        let lp = format!("{p}layers.{i}");
        let is_swa = i == 0;
        let e_layer = if is_swa { swa_w } else { rel_ext };
        add(format!("{lp}.attn.wq_du.weight"), true, vec![q_dim, d], 0.0);
        add(format!("{lp}.attn.wk_dv.weight"), true, vec![kv_dim, d], 0.0);
        add(format!("{lp}.attn.wv_dv.weight"), true, vec![kv_dim, d], 0.0);
        add(format!("{lp}.attn.wo_ud.weight"), true, vec![d, q_dim], 0.0);
        add(format!("{lp}.attn.gate_attn.weight"), true, vec![q_dim, d], 0.0);
        add(format!("{lp}.attn.wr_du.weight"), true, vec![rel_dim, d], 0.0);
        add(format!("{lp}.attn.attn_sink_proj.weight"), true, vec![h, d], 0.0);
        add(format!("{lp}.attn.q_l2_clip.scale"), false, vec![h, hd], 1.0);
        add(format!("{lp}.attn.rel_l2_clip.scale"), false, vec![h, d_rel], 1.0);
        add(format!("{lp}.attn.rel_logits_proj.proj"), false, vec![d_rel, e_layer], 0.0);
        if is_swa {
            add(format!("{lp}.attn_norm.weight"), false, vec![d], 1.0);
            add(format!("{lp}.attn.k_sconv.weight"), false, vec![kv_dim, k_conv], 0.0);
            add(format!("{lp}.attn.v_sconv.weight"), false, vec![kv_dim, k_conv], 0.0);
        } else {
            add(format!("{lp}.q_input_norm.weight"), false, vec![d], 1.0);
            add(format!("{lp}.k_input_norm.weight"), false, vec![d], 1.0);
            add(format!("{lp}.v_input_norm.weight"), false, vec![d], 1.0);
            add(format!("{lp}.attn.k_sconv.weight_proj"), true, vec![k_conv * hkv, d], 0.0);
            add(format!("{lp}.attn.v_sconv.weight_proj"), true, vec![k_conv * hkv, d], 0.0);
            add(format!("{lp}.attn.k_sconv.static_w"), false, vec![k_conv, kv_dim], 0.0);
            add(format!("{lp}.attn.v_sconv.static_w"), false, vec![k_conv, kv_dim], 0.0);
        }
        add(format!("{lp}.attn_sconv.weight"), false, vec![d, k_conv], 0.0);
        add(format!("{lp}.mlp_sconv.weight"), false, vec![d, k_conv], 0.0);
        if i > 0 {
            add(format!("{p}attn_res.attn_queries.{}", i - 1), false, vec![3, d], 0.0);
        }
        add(format!("{p}attn_res.mlp_queries.{i}"), false, vec![1, d], 0.0);
        add(format!("{lp}.mlp_norm.weight"), false, vec![d], 1.0);
        add(format!("{lp}.mlp.gate.weight"), true, vec![e, d], 0.0);
        add(format!("{lp}.mlp.experts.w13_weight"), true, vec![e, 2 * im, d], 0.0);
        add(format!("{lp}.mlp.experts.w2_weight"), true, vec![e, d, im], 0.0);
    }
    add(format!("{p}middle_cycle_cross_pass_queries"), false, vec![2, d], 0.0);
    add(format!("{p}middle_cycle_cross_pass_kv_queries"), false, vec![2, d], 0.0);
    for name in ["attn", "k", "v", "mlp"] {
        let cp = format!("{p}layers.1.controllers.{name}");
        add(format!("{cp}.down_weight"), true, vec![gate_rank, 2 * d], 0.0);
        add(format!("{cp}.gain_weight"), true, vec![d, gate_rank], 0.0);
        add(format!("{cp}.forget_weight"), true, vec![d, gate_rank], 0.0);
    }
    let refs: Vec<(&str, &str, &[usize], &[u8])> = owned
        .iter()
        .map(|(n, dt, sh, b)| (n.as_str(), *dt, sh.as_slice(), b.as_slice()))
        .collect();
    std::fs::write(dir.join("model.safetensors"), encode_raw_safetensors(&refs, &[]).unwrap()).unwrap();
}

#[test]
fn apply_edit_bundle_inkling2_num_layers_and_rollback_failure_escalation() {
    let tmp = TmpDir::new("ink2-and-rb");

    // 1. Inkling 2 (`model.layers.is_empty()`, `model.inkling2.layers.len() == 2`):
    //    `apply_edit_bundle` and `apply_wsp_patch_file` MUST apply layer 0 & layer 1 `o_proj`!
    let ink_dir = tmp.0.join("inkling2_bf16");
    write_tiny_pure_bf16_inkling2(&ink_dir);

    let bundle_path = tmp.0.join("ink2_edit.safetensors");
    save_edit_bundle_safetensors(
        &bundle_path,
        &[
            EditBundleEntry {
                layer: 0,
                module: EditModule::AttnOut,
                out_features: 32,
                in_features: 32,
                rank: 1,
                p_f64: vec![0.15; 32],
                q_f64: vec![1.0; 32],
            },
            EditBundleEntry {
                layer: 1,
                module: EditModule::AttnOut,
                out_features: 32,
                in_features: 32,
                rank: 1,
                p_f64: vec![-0.12; 32],
                q_f64: vec![1.0; 32],
            },
        ],
        &[],
    )
    .unwrap();
    let ink_bundle = parse_edit_bundle_safetensors(&bundle_path).unwrap();

    let mut ink_model = LlamaModel::load(&ink_dir, Device::Cpu).unwrap();
    assert!(ink_model.layers.is_empty());
    assert_eq!(ink_model.inkling2.as_ref().unwrap().layers.len(), 2);
    detach_mapped_float_wsp_targets(&mut ink_model).unwrap();

    let prompt = [1u32, 3, 5, 7];
    let base_bits: Vec<u32> = run_logits(&ink_model, &prompt).iter().map(|x| x.to_bits()).collect();
    let mut sess = WeightEditSession::new(&ink_model).unwrap();
    sess.snapshot();
    let applied = sess
        .apply_edit_bundle(&mut ink_model, &ink_bundle, &EditRegionScale::default(), false)
        .unwrap();
    assert_eq!(applied, 2, "Inkling 2 apply_edit_bundle must apply both layers, not 0");
    let edit_bits: Vec<u32> = run_logits(&ink_model, &prompt).iter().map(|x| x.to_bits()).collect();
    assert_ne!(base_bits, edit_bits);
    assert!(sess.rollback(&mut ink_model).unwrap());
    let rest_bits: Vec<u32> = run_logits(&ink_model, &prompt).iter().map(|x| x.to_bits()).collect();
    assert_eq!(rest_bits, base_bits, "Inkling 2 rollback must restore 0-ULP");

    // Also verify `--wsp-patch edit.safetensors` (`apply_wsp_patch_file`) applies on Inkling 2!
    let mut ink_hot = LlamaModel::load(&ink_dir, Device::Cpu).unwrap();
    let rep = apply_wsp_patch_file(&mut ink_hot, &ink_dir, &bundle_path).unwrap();
    assert_eq!(rep.ops_applied, 2);
    assert!(rep.digest.is_some());
    assert!(ink_hot.wsp_mutated());

    // 2. Rollback failure escalation: calling `session_a.apply_edit_bundle(&mut model_b, ...)`
    //    fails `apply` and fails `rollback` -> must escalate to `Error::Internal`, set
    //    `wsp_mutated = true`, clear `wsp_patch_digest`, and increment `wsp_edit_epoch`!
    let dense_dir = tmp.0.join("dense_rb");
    write_synth_dense_model(&dense_dir, 0x7777_8888, 2);
    let model_a = LlamaModel::load(&dense_dir, Device::Cpu).unwrap();
    let mut model_b = LlamaModel::load(&dense_dir, Device::Cpu).unwrap();
    detach_mapped_float_wsp_targets(&mut model_b).unwrap();
    let mut sess_a = WeightEditSession::new(&model_a).unwrap();
    let mut sess_b = WeightEditSession::new(&model_b).unwrap();
    let bad_bundle = EditBundle {
        entries: vec![EditBundleEntry {
            layer: 0,
            module: EditModule::AttnOut,
            out_features: 16,
            in_features: 16,
            rank: 1,
            p_f64: vec![0.1; 16],
            q_f64: vec![1.0; 16],
        }],
        metadata: Vec::new(),
    };
    let err = sess_a
        .apply_edit_bundle(&mut model_b, &bad_bundle, &EditRegionScale::default(), false)
        .unwrap_err();
    assert!(
        matches!(err, Error::Internal(ref s) if s.contains("rollback also failed")),
        "expected Error::Internal escalating rollback failure, got {err:?}"
    );
    assert!(model_b.wsp_mutated());
    assert_eq!(model_b.wsp_patch_digest(), None);
    // Confirm `model_b.wsp_edit_epoch` was bumped: a clean snapshot/apply/rollback on `sess_b`
    // (which expected the pre-bump epoch) sees lineage loss and preserves `wsp_mutated == true`.
    sess_b.snapshot();
    sess_b
        .apply(
            &mut model_b,
            &EditOp::ScaleColumns { layer: 0, target: ColumnTarget::AttnOut, cols: vec![0], scale: 0.9 },
        )
        .unwrap();
    assert!(sess_b.rollback(&mut model_b).unwrap());
    assert!(model_b.wsp_mutated(), "bumped wsp_edit_epoch must break prior session lineage");
    assert_eq!(model_b.wsp_patch_digest(), None);
}

#[test]
fn offline_patcher_bf16_sidecar_prequantized_and_ragged_192x192_fp8_block_size() {
    let tmp = TmpDir::new("fp8-bf16-ragged");

    // Part A: On-disk BF16-sidecar checkpoint with sub-BF16-ULP bump witness.
    let bf16_src = tmp.0.join("bf16_sidecar_src");
    std::fs::create_dir_all(&bf16_src).unwrap();
    let s0_bf16 = f32_to_bf16(1.0_f32);
    let mut w_bf16_side = vec![0x00u8; 4 * 4];
    w_bf16_side[0] = 0x7e; // +448.0 * 1.0 = 448.0
    let s_bf16_bytes = s0_bf16.to_le_bytes().to_vec();
    std::fs::write(
        bf16_src.join("config.json"),
        r#"{"model_type":"qwen3","num_hidden_layers":1,"quantization_config":{"weight_block_size":[4,4]}}"#,
    )
    .unwrap();
    std::fs::write(
        bf16_src.join("model.safetensors"),
        encode_raw_safetensors(
            &[
                ("model.layers.0.self_attn.o_proj.weight", "F8_E4M3", &[4, 4], &w_bf16_side),
                ("model.layers.0.self_attn.o_proj.weight_scale_inv", "BF16", &[1, 1], &s_bf16_bytes),
            ],
            &[],
        )
        .unwrap(),
    )
    .unwrap();
    let bf16_bundle = EditBundle {
        entries: vec![EditBundleEntry {
            layer: 0,
            module: EditModule::AttnOut,
            out_features: 4,
            in_features: 4,
            rank: 1,
            p_f64: vec![1.0, 0.0, 0.0, 0.0],
            q_f64: vec![1.0, 0.0, 0.0, 0.0],
        }],
        metadata: Vec::new(),
    };
    let bf16_out = tmp.0.join("bf16_sidecar_out");
    let bf16_rep = patch_safetensors_dir_from_edit_bundle(
        &bf16_src,
        &bf16_bundle,
        &bf16_out,
        &PatchEditBundleOpts::default(),
    )
    .unwrap();
    assert_eq!(bf16_rep.tensors[0].format, "FP8_BF16SCALE");
    assert_eq!(bf16_rep.tensors[0].audit.blocks_bumped, 1);

    let st_out = SafeTensors::open(bf16_out.join("model.safetensors"), Device::Cpu).unwrap();
    let got_w = st_out.raw_bytes("model.layers.0.self_attn.o_proj.weight").unwrap();
    let got_s_raw = st_out.raw_bytes("model.layers.0.self_attn.o_proj.weight_scale_inv").unwrap();
    let got_s_bf16 = u16::from_le_bytes([got_s_raw[0], got_s_raw[1]]);
    let reloaded_bumped = usize::from(got_s_bf16 > s0_bf16);
    assert_eq!(reloaded_bumped, bf16_rep.tensors[0].audit.blocks_bumped);
    let s_old = f64::from(bf16_to_f32(s0_bf16));
    let s_new = f64::from(bf16_to_f32(got_s_bf16));
    let got_delta = f64::from(decode_e4m3fn(got_w[0])) * s_new - f64::from(decode_e4m3fn(w_bf16_side[0])) * s_old;
    assert!(
        (got_delta - bf16_rep.tensors[0].audit.gain_ratio).abs() <= 1e-12,
        "on-disk BF16 sidecar reloaded gain {got_delta} != reported {}",
        bf16_rep.tensors[0].audit.gain_ratio
    );
    assert!(got_delta > 0.0, "BF16 sidecar edit must survive disk reload");

    // Part B: Ragged [192, 192] FP8 matrix with explicit [128, 128] blocks ([2, 2] grid) and
    // distinct scales across the real 128 boundary.
    let (m, n, bm, bn) = (192usize, 192usize, 128usize, 128usize);
    let tile_scales = [0.01_f32, 0.08_f32, 0.16_f32, 0.04_f32];
    let mut rng = Rng::new(0x9a66_ed01);
    let mut w_rag = vec![0u8; m * n];
    for i in 0..m {
        for j in 0..n {
            let s = tile_scales[(i / bm) * 2 + (j / bn)];
            let v = rng.uniform(-10.0, 10.0) * s;
            w_rag[i * n + j] = encode_e4m3fn_rne_saturating(v / s).unwrap();
        }
    }
    let rag_src = tmp.0.join("ragged_192_src");
    std::fs::create_dir_all(&rag_src).unwrap();
    let rag_st = encode_raw_safetensors(
        &[
            ("model.layers.0.self_attn.o_proj.weight", "F8_E4M3", &[m, n], &w_rag),
            ("model.layers.0.self_attn.o_proj.weight_scale_inv", "F32", &[2, 2], &f32_bytes(&tile_scales)),
        ],
        &[],
    )
    .unwrap();
    std::fs::write(rag_src.join("model.safetensors"), &rag_st).unwrap();
    // Edit strictly in rows 96..128, cols 96..128 (inside real tile (0,0) scale 0.01, whereas a
    // wrongly inferred [96,96] grid would put them in tile (1,1) with scale 0.04!).
    let mut p_rag = vec![0.0_f64; m];
    let mut q_rag = vec![0.0_f64; n];
    for k in 96..128 {
        p_rag[k] = 0.03;
        q_rag[k] = 1.0;
    }
    let rag_bundle = EditBundle {
        entries: vec![EditBundleEntry {
            layer: 0,
            module: EditModule::AttnOut,
            out_features: m,
            in_features: n,
            rank: 1,
            p_f64: p_rag.clone(),
            q_f64: q_rag.clone(),
        }],
        metadata: Vec::new(),
    };

    // Without weight_block_size -> refused fail-closed!
    std::fs::write(rag_src.join("config.json"), r#"{"model_type":"qwen3","num_hidden_layers":1}"#).unwrap();
    assert!(
        patch_safetensors_dir_from_edit_bundle(&rag_src, &rag_bundle, &tmp.0.join("rag_no_cfg"), &PatchEditBundleOpts::default())
            .is_err()
    );
    // With mismatched weight_block_size [64, 64] -> refused fail-closed!
    std::fs::write(
        rag_src.join("config.json"),
        r#"{"model_type":"qwen3","num_hidden_layers":1,"quantization_config":{"weight_block_size":[64,64]}}"#,
    )
    .unwrap();
    assert!(
        patch_safetensors_dir_from_edit_bundle(&rag_src, &rag_bundle, &tmp.0.join("rag_bad_cfg"), &PatchEditBundleOpts::default())
            .is_err()
    );
    // With explicit [128, 128] -> patches cleanly across real 128 boundary!
    std::fs::write(
        rag_src.join("config.json"),
        r#"{"model_type":"qwen3","num_hidden_layers":1,"quantization_config":{"weight_block_size":[128,128]}}"#,
    )
    .unwrap();
    let rag_out = tmp.0.join("rag_ok_out");
    let rag_rep = patch_safetensors_dir_from_edit_bundle(
        &rag_src,
        &rag_bundle,
        &rag_out,
        &PatchEditBundleOpts::default(),
    )
    .unwrap();
    let st_rag = SafeTensors::open(rag_out.join("model.safetensors"), Device::Cpu).unwrap();
    let got_rag_w = st_rag.raw_bytes("model.layers.0.self_attn.o_proj.weight").unwrap();
    let got_rag_s_raw = st_rag.raw_bytes("model.layers.0.self_attn.o_proj.weight_scale_inv").unwrap();
    let got_rag_s: Vec<f32> = got_rag_s_raw.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect();
    let (mut num, mut den) = (0.0_f64, 0.0_f64);
    for i in 0..m {
        for j in 0..n {
            let tidx = (i / bm) * 2 + (j / bn);
            let w0 = f64::from(decode_e4m3fn(w_rag[i * n + j])) * f64::from(tile_scales[tidx]);
            let w1 = f64::from(decode_e4m3fn(got_rag_w[i * n + j])) * f64::from(got_rag_s[tidx]);
            let tgt = p_rag[i] * q_rag[j];
            num += (w1 - w0) * tgt;
            den += tgt * tgt;
        }
    }
    let rag_gain = num / den;
    assert!((0.985..=1.015).contains(&rag_gain), "ragged 192x192 gain {rag_gain} out of [0.985, 1.015]");
    assert!((rag_gain - rag_rep.tensors[0].audit.gain_ratio).abs() <= 1e-12);
}

#[test]
fn export_project_columns_gemma4_post_norm_pullback_matches_live_and_refuses_unknown_pullback() {
    let tmp = TmpDir::new("g4-pullback");
    let g4_dir = tmp.0.join("g4_base");
    g4st::write_checkpoint(&g4_dir);

    let mut live = LlamaModel::load(&g4_dir, Device::Cpu).unwrap();
    detach_mapped_float_wsp_targets(&mut live).unwrap();
    let mut sess = WeightEditSession::new(&live).unwrap();

    // Non-uniform residual direction so Gemma 4 post_attention_layernorm / post_feedforward_layernorm
    // * post_feedforward_layernorm_1 + layer_scalar pullback changes the weight-space direction!
    let dir: Vec<f32> = (0..g4st::D).map(|i| if i % 2 == 0 { 1.0 } else { -0.5 } + (i as f32) * 0.05).collect();
    sess.apply(
        &mut live,
        &EditOp::ProjectColumns {
            layer: 0,
            target: ColumnTarget::AttnOut,
            cols: vec![0, 3, 7],
            dir_f32: dir.clone(),
            alpha: 1.5,
            norm_preserving: false,
        },
    )
    .unwrap();
    sess.apply(
        &mut live,
        &EditOp::ProjectColumns {
            layer: 0,
            target: ColumnTarget::DenseMlp,
            cols: vec![1, 4],
            dir_f32: dir.clone(),
            alpha: 1.25,
            norm_preserving: true,
        },
    )
    .unwrap();

    let edits_path = tmp.0.join("g4_edits.json");
    std::fs::write(&edits_path, sess.edits_json()).unwrap();
    let live_logits = run_logits(&live, &g4st::TOKENS);

    // Export header-only to edit.safetensors and apply onto a fresh Gemma 4 base via --wsp-patch!
    let exp_st = tmp.0.join("g4_exported.safetensors");
    export_edits_to_adapter(
        &g4_dir,
        &edits_path,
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
    let rep = apply_wsp_patch_file(&mut patched, &g4_dir, &exp_st).unwrap();
    assert_eq!(rep.ops_applied, 2);
    let patched_logits = run_logits(&patched, &g4st::TOKENS);
    let diff = reference::check::max_abs_diff(&live_logits, &patched_logits);
    assert!(diff < 1e-3, "Gemma 4 post-norm pullback export logit diff {diff} >= 1e-3");

    // Unrecognized arch with a post-norm pullback tensor must fail closed with Error::Unsupported.
    let fake_dir = tmp.0.join("unknown_postnorm");
    std::fs::create_dir_all(&fake_dir).unwrap();
    std::fs::write(fake_dir.join("config.json"), r#"{"model_type":"custom_postnorm","num_hidden_layers":1}"#).unwrap();
    std::fs::write(
        fake_dir.join("model.safetensors"),
        encode_raw_safetensors(
            &[
                ("model.layers.0.self_attn.o_proj.weight", "F32", &[g4st::D, g4st::D], &f32_bytes(&[0.1; g4st::D * g4st::D])),
                ("model.layers.0.post_feedforward_layernorm.weight", "F32", &[g4st::D], &f32_bytes(&[1.5; g4st::D])),
            ],
            &[],
        )
        .unwrap(),
    )
    .unwrap();
    let err = export_edits_to_adapter(
        &fake_dir,
        &edits_path,
        &tmp.0.join("should_fail.safetensors"),
        &ExportEditsOpts {
            format: ExportFormat::EditSafetensors,
            dtype: ExportDtype::F32,
            region_scale: EditRegionScale::default(),
            include_mtp: false,
        },
    )
    .unwrap_err();
    assert!(matches!(err, Error::Unsupported(_)), "expected Error::Unsupported, got {err:?}");
}

#[test]
fn export_mixed_additive_and_column_ops_preserves_exact_source_order() {
    let tmp = TmpDir::new("mixed-order");
    let model_dir = tmp.0.join("base");
    write_synth_dense_model(&model_dir, 0x5050_6060, 2);
    let prompt = [1u32, 4, 7, 11];

    let mut r = Rng::new(0x2222_3333);
    let u_lr: Vec<f64> = (0..16 * 2).map(|_| (r.uniform(-1.0, 1.0) as f64) * 0.2).collect();
    let v_lr: Vec<f64> = (0..16 * 2).map(|_| r.uniform(-1.0, 1.0) as f64).collect();
    let op_add = EditOp::AddLowRank {
        layer: 0,
        target: ColumnTarget::AttnOut,
        cols: None,
        rank: 2,
        u_f64: u_lr,
        v_f64: v_lr,
    };
    let op_scale = EditOp::ScaleColumns {
        layer: 0,
        target: ColumnTarget::AttnOut,
        cols: vec![0, 2, 5],
        scale: 0.25,
    };

    let run_order = |tag: &str, ops: &[EditOp]| -> Vec<f32> {
        let mut live = LlamaModel::load(&model_dir, Device::Cpu).unwrap();
        detach_mapped_float_wsp_targets(&mut live).unwrap();
        let mut sess = WeightEditSession::new(&live).unwrap();
        for op in ops {
            sess.apply(&mut live, op).unwrap();
        }
        let edits_p = tmp.0.join(format!("edits_{tag}.json"));
        std::fs::write(&edits_p, sess.edits_json()).unwrap();
        let live_logits = run_logits(&live, &prompt);

        let peft_dir = tmp.0.join(format!("peft_{tag}"));
        export_edits_to_adapter(
            &model_dir,
            &edits_p,
            &peft_dir,
            &ExportEditsOpts {
                format: ExportFormat::Peft,
                dtype: ExportDtype::F32,
                region_scale: EditRegionScale::default(),
                include_mtp: false,
            },
        )
        .unwrap();
        let mut base = LlamaModel::load(&model_dir, Device::Cpu).unwrap();
        LoraAdapter::load_into(&peft_dir, &mut base).unwrap();
        let peft_logits = run_logits(&base, &prompt);
        let diff = reference::check::max_abs_diff(&live_logits, &peft_logits);
        assert!(diff < 1e-4, "{tag}: exported PEFT logit diff {diff} >= 1e-4");
        live_logits
    };

    let logits_add_then_scale = run_order("add_then_scale", &[op_add.clone(), op_scale.clone()]);
    let logits_scale_then_add = run_order("scale_then_add", &[op_scale, op_add]);
    let order_diff = reference::check::max_abs_diff(&logits_add_then_scale, &logits_scale_then_add);
    assert!(order_diff > 1e-3, "add-then-scale and scale-then-add must produce distinct logits (got diff={order_diff})");
}

#[test]
fn apply_edits_cli_refuses_bundle_flags_on_json_and_fails_fast_on_session_gguf() {
    let tmp = TmpDir::new("cli-refusals");
    let bin = env!("CARGO_BIN_EXE_rustymetal");
    let model_dir = tmp.0.join("dense");
    write_synth_dense_model(&model_dir, 0x3333_4444, 1);
    let mut m = LlamaModel::load(&model_dir, Device::Cpu).unwrap();
    detach_mapped_float_wsp_targets(&mut m).unwrap();
    let sess = WeightEditSession::new(&m).unwrap();
    let edits_json = tmp.0.join("edits.json");
    let session_json = tmp.0.join("session_state.json");
    std::fs::write(&edits_json, sess.edits_json()).unwrap();
    sess.save_state(&m, &session_json).unwrap();

    // 1. Every bundle-only flag with JSON --edits exits 2.
    let bundle_only_flags: &[&[&str]] = &[
        &["--dirty-shards-only"],
        &["--scale", "1.0"],
        &["--loop-scale", "1.2"],
        &["--coda-scale", "1.2"],
        &["--mtp-scale", "1.2"],
        &["--loop-layers", "0..1"],
        &["--no-mtp"],
        &["--feedback-rounds", "2"],
        &["--max-scale-bump", "2"],
    ];
    for extra in bundle_only_flags {
        let out = Command::new(bin)
            .args([
                "wsp",
                "apply-edits",
                "--model",
                model_dir.to_str().unwrap(),
                "--edits",
                edits_json.to_str().unwrap(),
                "--out",
                tmp.0.join("unused_out").to_str().unwrap(),
            ])
            .args(*extra)
            .output()
            .unwrap();
        assert_eq!(
            out.status.code(),
            Some(2),
            "expected exit 2 for bundle-only flag {extra:?} with edits.json, stderr={}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    // 2. session_state.json onto .gguf fails fast BEFORE loading --model (even if nonexistent).
    let missing_gguf = tmp.0.join("does_not_exist.gguf");
    let out_gguf_sess = Command::new(bin)
        .args([
            "wsp",
            "apply-edits",
            "--model",
            missing_gguf.to_str().unwrap(),
            "--edits",
            session_json.to_str().unwrap(),
            "--out",
            tmp.0.join("out.gguf").to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_eq!(out_gguf_sess.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&out_gguf_sess.stderr);
    assert!(
        stderr.contains("apply-edits: session_state.json replay onto .gguf requires edits.json or edit.safetensors"),
        "expected fast session+gguf refusal before model load, got stderr={stderr:?}"
    );
}
