//! Consolidated tests for `wsp-arch-hygiene-and-gemma4-ple`:
//! 1. Plural `mlp.shared_experts.*` loading, editing, replay, `session.json`, and patched export
//!    alongside singular `mlp.shared_expert.*` (plus ambiguous/incomplete refusals).
//! 2. Inkling 2 / Inkling 2 Loop `build_cov_cache` using `ink.layers.len()` when `model.layers`
//!    is empty, with `0-ULP` GPU == CPU parity across looped virtual slots.
//! 3. Gemma 4 E2B/E4B PLE + shared-KV Exact probes (`attention_weights_at`, `attention_o_inputs_at`,
//!    `mlp_activations_at`) matching `gemma4.rs` Exact forward `0-ULP` GPU == CPU, preserving the
//!    verbatim image-token probe refusal.
//! 4. Gemma 4 E2B/E4B `DampPleRows` + `DenseMlp` edit/rollback/replay `0-ULP` parity and verbatim
//!    `PleTable(0)` CoW GGUF export refusal.

use crate::tmp_path::TmpPath;
use crate::{err_msg, write_tiny_tokenizer};
use reference::cholesky::PackedTileCholesky;
use reference::fp::f32_to_bf16;
use rustymetal::finetune::{PatchOpts, save_patched_safetensors};
use rustymetal::gguf::{ArrayValue, GgmlType, Gguf, GgufLoadOptions, Value};
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use rustymetal::nn::LlamaModel;
use rustymetal::steer::MlpActivationKind;
use rustymetal::vision::ImageEmbedding;
use rustymetal::vision::media::MediaStore;
use rustymetal::wsp::report::{collect_patched_tensors, parse_edits_json_v2, replay_edits_json};
use rustymetal::wsp::{
    ColumnTarget, CovBuildConfig, CovCacheReader, CovTargetMode, EditOp, WeightEditSession,
    build_cov_cache, cov_corpus_sha256, detach_mapped_float_wsp_targets, save_patched_gguf_cow,
};
use rustymetal::{Array, Device, Dtype, Error, ExecMode, safetensors};
use std::path::Path;
use std::sync::Arc;

fn prng_vals(n: usize, mut s: u64, scale: f32, center: f32) -> Vec<f32> {
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((s >> 40) as f32) / ((1u64 << 24) as f32);
            center + (2.0 * u - 1.0) * scale
        })
        .collect()
}

fn tile_bits(g: &PackedTileCholesky) -> Vec<u64> {
    g.raw_tiles().iter().flat_map(|t| t.iter().map(|v| v.to_bits())).collect()
}

fn write_moe_shared_bf16(dir: &Path, plural: bool, both: bool, incomplete_plural: bool, seed: u64) {
    let (nl, d, f_exp, f_sh, num_e, top_k, v, h, hkv) = (2usize, 16, 12, 8, 4, 2, 32, 2, 1);
    let hd = d / h;
    let cfg = format!(
        r#"{{"model_type":"qwen3_moe","hidden_size":{d},"num_hidden_layers":{nl},"num_attention_heads":{h},
        "num_key_value_heads":{hkv},"head_dim":{hd},"intermediate_size":{f_exp},"moe_intermediate_size":{f_exp},
        "shared_expert_intermediate_size":{f_sh},"num_experts":{num_e},"num_experts_per_tok":{top_k},
        "decoder_sparse_step":1,"norm_topk_prob":true,"vocab_size":{v},"rms_norm_eps":1e-06,
        "rope_theta":1000000.0,"tie_word_embeddings":true}}"#
    );
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join("config.json"), cfg).unwrap();
    write_tiny_tokenizer(dir, v);
    let mut s = seed;
    let mut arrs: Vec<(String, Array)> = Vec::new();
    let mut add = |name: String, shape: &[usize], scale: f32, center: f32| {
        s = s.wrapping_add(17);
        let vals = prng_vals(shape.iter().product(), s, scale, center);
        arrs.push((name, Array::from_slice(&vals, shape, Device::Cpu).unwrap().astype(Dtype::BF16)));
    };
    add("model.embed_tokens.weight".into(), &[v, d], 0.35, 0.0);
    for l in 0..nl {
        let lp = format!("model.layers.{l}");
        add(format!("{lp}.self_attn.q_proj.weight"), &[h * hd, d], 0.25, 0.0);
        add(format!("{lp}.self_attn.k_proj.weight"), &[hkv * hd, d], 0.25, 0.0);
        add(format!("{lp}.self_attn.v_proj.weight"), &[hkv * hd, d], 0.25, 0.0);
        add(format!("{lp}.self_attn.o_proj.weight"), &[d, h * hd], 0.25, 0.0);
        add(format!("{lp}.self_attn.q_norm.weight"), &[hd], 0.1, 1.0);
        add(format!("{lp}.self_attn.k_norm.weight"), &[hd], 0.1, 1.0);
        add(format!("{lp}.mlp.gate.weight"), &[num_e, d], 0.4, 0.0);
        add(format!("{lp}.mlp.experts.gate_up_proj"), &[num_e, 2 * f_exp, d], 0.25, 0.0);
        add(format!("{lp}.mlp.experts.down_proj"), &[num_e, d, f_exp], 0.25, 0.0);
        let stem = if plural { "shared_experts" } else { "shared_expert" };
        if !(incomplete_plural && l == 0) {
            add(format!("{lp}.mlp.{stem}.gate_proj.weight"), &[f_sh, d], 0.25, 0.0);
        }
        add(format!("{lp}.mlp.{stem}.up_proj.weight"), &[f_sh, d], 0.25, 0.0);
        add(format!("{lp}.mlp.{stem}.down_proj.weight"), &[d, f_sh], 0.25, 0.0);
        add(format!("{lp}.mlp.shared_expert_gate.weight"), &[1, d], 0.25, 0.0);
        if both && l == 0 {
            add(format!("{lp}.mlp.shared_expert.gate_proj.weight"), &[f_sh, d], 0.25, 0.0);
            add(format!("{lp}.mlp.shared_expert.up_proj.weight"), &[f_sh, d], 0.25, 0.0);
            add(format!("{lp}.mlp.shared_expert.down_proj.weight"), &[d, f_sh], 0.25, 0.0);
        }
        add(format!("{lp}.input_layernorm.weight"), &[d], 0.1, 1.0);
        add(format!("{lp}.post_attention_layernorm.weight"), &[d], 0.1, 1.0);
    }
    add("model.norm.weight".into(), &[d], 0.1, 1.0);
    let refs: Vec<(&str, &Array)> = arrs.iter().map(|(n, a)| (n.as_str(), a)).collect();
    safetensors::save(dir.join("model.safetensors"), &refs, &[("format", "pt")]).unwrap();
}

#[test]
fn plural_shared_experts_load_edit_replay_session_and_safetensors_0ulp() {
    let _g = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let work = TmpPath::dir("wsp-plural-sh", "work");
    let sing_dir = work.join("singular");
    let plur_dir = work.join("plural");
    let both_dir = work.join("ambiguous");
    let inc_dir = work.join("incomplete");
    write_moe_shared_bf16(&sing_dir, false, false, false, 0x1001);
    write_moe_shared_bf16(&plur_dir, true, false, false, 0x1001);
    write_moe_shared_bf16(&both_dir, true, true, false, 0x1001);
    write_moe_shared_bf16(&inc_dir, true, false, true, 0x1001);

    // Ambiguous and incomplete plural checkpoints fail closed with Error::Format.
    assert!(matches!(LlamaModel::load(&both_dir, Device::Cpu), Err(Error::Format(ref m)) if m.contains("ambiguous shared_expert and shared_experts")));
    assert!(matches!(LlamaModel::load(&inc_dir, Device::Cpu), Err(Error::Format(ref m)) if m.contains("incomplete shared_experts")));

    let toks = [1u32, 3, 5, 7, 11];
    let ms_g = LlamaModel::load(&sing_dir, Device::Gpu).unwrap();
    let mut mp_g = LlamaModel::load(&plur_dir, Device::Gpu).unwrap();
    let mut mp_c = LlamaModel::load(&plur_dir, Device::Cpu).unwrap();

    // Identical weights under singular vs plural names produce 0-ULP identical logits GPU == CPU.
    let base_s = ms_g.logits_from_hidden(&ms_g.hidden_states(&toks).unwrap()).unwrap().to_bits().unwrap();
    let base_pg = mp_g.logits_from_hidden(&mp_g.hidden_states(&toks).unwrap()).unwrap().to_bits().unwrap();
    let base_pc = mp_c.logits_from_hidden(&mp_c.hidden_states(&toks).unwrap()).unwrap().to_bits().unwrap();
    assert_eq!(base_s, base_pg, "singular vs plural load 0-ULP");
    assert_eq!(base_pg, base_pc, "plural GPU == CPU 0-ULP");

    detach_mapped_float_wsp_targets(&mut mp_g).unwrap();
    detach_mapped_float_wsp_targets(&mut mp_c).unwrap();
    let mut sess_g = WeightEditSession::new(&mp_g).unwrap();
    let mut sess_c = WeightEditSession::new(&mp_c).unwrap();
    sess_g.snapshot();
    sess_c.snapshot();
    let dir_f32: Vec<f32> = (0..16).map(|i| if i % 2 == 0 { 0.5 } else { -0.25 }).collect();
    let op = EditOp::ProjectColumns {
        layer: 0,
        target: ColumnTarget::SharedExpert,
        cols: vec![0, 2, 5],
        dir_f32,
        alpha: 0.75,
        norm_preserving: true,
    };
    sess_g.apply(&mut mp_g, &op).unwrap();
    sess_c.apply(&mut mp_c, &op).unwrap();

    let ed_pg = mp_g.logits_from_hidden(&mp_g.hidden_states(&toks).unwrap()).unwrap().to_bits().unwrap();
    let ed_pc = mp_c.logits_from_hidden(&mp_c.hidden_states(&toks).unwrap()).unwrap().to_bits().unwrap();
    assert_eq!(ed_pg, ed_pc, "edited plural GPU == CPU 0-ULP");
    assert_ne!(ed_pg, base_pg, "SharedExpert projection must alter logits");

    // LIFO rollback restores exact 0-ULP base logits, then re-apply and commit for state save.
    sess_g.rollback(&mut mp_g).unwrap();
    assert_eq!(
        mp_g.logits_from_hidden(&mp_g.hidden_states(&toks).unwrap()).unwrap().to_bits().unwrap(),
        base_pg
    );
    sess_g.snapshot();
    sess_g.apply(&mut mp_g, &op).unwrap();
    assert!(sess_g.commit());

    // Both edits.json and session.json emit plural `mlp.shared_experts.down_proj.weight`.
    let edits_txt = sess_g.edits_json();
    assert!(
        edits_txt.contains("model.layers.0.mlp.shared_experts.down_proj.weight"),
        "edits.json should emit plural name: {edits_txt}"
    );
    let sess_path = work.join("session.json");
    sess_g.save_state(&mp_g, &sess_path).unwrap();
    let sess_txt = std::fs::read_to_string(&sess_path).unwrap();
    assert!(
        sess_txt.contains("model.layers.0.mlp.shared_experts.down_proj.weight"),
        "session.json should emit plural name"
    );

    // Replay edits.json + cross-spelling singular safetensors_tensor_name + plural target_kind.
    let mut mp_rep = LlamaModel::load(&plur_dir, Device::Gpu).unwrap();
    let _ = replay_edits_json(&mut mp_rep, Some(&plur_dir), &edits_txt).unwrap();
    let rep_bits = mp_rep.logits_from_hidden(&mp_rep.hidden_states(&toks).unwrap()).unwrap().to_bits().unwrap();
    assert_eq!(rep_bits, ed_pg, "replay edits.json on plural 0-ULP");

    let cross_txt = edits_txt
        .replace("mlp.shared_experts.down_proj.weight", "mlp.shared_expert.down_proj.weight")
        .replace("\"target_kind\":\"shared_expert\"", "\"target_kind\":\"shared_experts\"");
    assert_eq!(parse_edits_json_v2(&cross_txt).unwrap().len(), 1);
    let mut mp_cross = LlamaModel::load(&plur_dir, Device::Cpu).unwrap();
    let _ = replay_edits_json(&mut mp_cross, Some(&plur_dir), &cross_txt).unwrap();
    let cross_bits = mp_cross.logits_from_hidden(&mp_cross.hidden_states(&toks).unwrap()).unwrap().to_bits().unwrap();
    assert_eq!(cross_bits, ed_pc, "cross-spelling replay 0-ULP");

    // session.json reload onto pristine plural model matches 0-ULP.
    let mut mp_state = LlamaModel::load(&plur_dir, Device::Cpu).unwrap();
    let _ = WeightEditSession::load_state(&mut mp_state, &sess_path).unwrap();
    assert_eq!(
        mp_state.logits_from_hidden(&mp_state.hidden_states(&toks).unwrap()).unwrap().to_bits().unwrap(),
        ed_pc
    );

    // Patched safetensors export resolves plural tensor name and reloads 0-ULP identical.
    let patches = collect_patched_tensors(&mp_g, &plur_dir, &sess_g).unwrap();
    assert_eq!(patches.len(), 1);
    assert_eq!(patches[0].name, "model.layers.0.mlp.shared_experts.down_proj.weight");
    let out_dir = work.join("plural_patched");
    save_patched_safetensors(&plur_dir, &out_dir, &patches, &PatchOpts::default()).unwrap();
    let mp_reloaded = LlamaModel::load(&out_dir, Device::Gpu).unwrap();
    assert_eq!(
        mp_reloaded.logits_from_hidden(&mp_reloaded.hidden_states(&toks).unwrap()).unwrap().to_bits().unwrap(),
        ed_pg,
        "patched plural safetensors reload 0-ULP"
    );
}

fn write_tiny_inkling2_loop_hf(dir: &Path) {
    std::fs::create_dir_all(dir).unwrap();
    let (d, h, hkv, hd, d_rel, rel_ext, swa_w, k_conv) = (32, 2, 1, 16, 4, 8, 8, 4);
    let (q_dim, kv_dim, rel_dim) = (h * hd, hkv * hd, h * d_rel);
    let (e, im, vocab, vocab_unpad, gate_rank) = (2, 16, 32, 28, 4);
    let cfg = format!(
        r#"{{
  "model_type": "inkling2_loop",
  "architectures": ["Inkling2LoopForConditionalGeneration"],
  "text_config": {{
    "model_type": "inkling2_loop_text",
    "model_max_length": 1024,
    "hidden_size": {d}, "num_hidden_layers": 2,
    "vocab_size": {vocab}, "unpadded_vocab_size": {vocab_unpad},
    "num_attention_heads": {h}, "num_key_value_heads": {hkv}, "head_dim": {hd},
    "swa_head_dim": {hd}, "swa_num_attention_heads": {h}, "swa_num_key_value_heads": {hkv},
    "d_rel": {d_rel}, "rel_extent": {rel_ext}, "sliding_window_size": {swa_w},
    "q_bias": false, "o_bias": false,
    "log_scaling_n_floor": 16, "log_scaling_alpha": 0.1, "rms_norm_eps": 1e-6,
    "use_value_norm_no_gamma": true, "qk_l2_clip_threshold": 16.0, "rel_l2_clip_threshold": 8.0,
    "local_layer_ids": [0], "sconv_kernel_size": {k_conv}, "final_logit_softcapping": 30.0,
    "n_layers_per_attn_res_block": 1, "attn_res_normalize_values": true,
    "n_routed_experts": {e}, "num_experts_per_tok": 1, "n_shared_experts": 0,
    "intermediate_size": {im}, "mlp_gate_softcap": 4.0, "mlp_up_softcap": 25.0, "route_scale": 1.0,
    "loop_config": {{"core_start": 1, "core_end": 2, "num_passes": 2, "gate_rank": {gate_rank}, "is_varloop": false}}
  }}
}}"#
    );
    std::fs::write(dir.join("config.json"), cfg).unwrap();
    write_tiny_tokenizer(dir, vocab);
    let bf16_t = |name: String, shape: Vec<usize>, seed: u32| -> (String, &'static str, Vec<usize>, Vec<u8>) {
        let n: usize = shape.iter().product();
        let mut bytes = Vec::with_capacity(n * 2);
        for i in 0..n {
            let x = ((i as u32).wrapping_mul(2654435761) ^ seed) as f32 / (u32::MAX as f32) - 0.5;
            bytes.extend_from_slice(&f32_to_bf16(x * 0.25).to_le_bytes());
        }
        (name, "BF16", shape, bytes)
    };
    let f32_t = |name: String, shape: Vec<usize>, seed: u32| -> (String, &'static str, Vec<usize>, Vec<u8>) {
        let n: usize = shape.iter().product();
        let mut bytes = Vec::with_capacity(n * 4);
        for i in 0..n {
            let x = ((i as u32).wrapping_mul(2246822519) ^ seed) as f32 / (u32::MAX as f32) - 0.5;
            bytes.extend_from_slice(&(x * 0.2).to_le_bytes());
        }
        (name, "F32", shape, bytes)
    };
    let p = "model.llm.";
    let mut ts = vec![
        bf16_t(format!("{p}embed.weight"), vec![vocab, d], 1),
        f32_t(format!("{p}embed_norm.weight"), vec![d], 2),
        f32_t(format!("{p}norm.weight"), vec![d], 3),
        f32_t(format!("{p}attn_res.output_query"), vec![1, d], 4),
        bf16_t(format!("{p}unembed.weight"), vec![vocab, d], 5),
    ];
    for i in 0..2usize {
        let lp = format!("{p}layers.{i}");
        let is_swa = i == 0;
        let e_layer = if is_swa { swa_w } else { rel_ext };
        let seed = (i as u32 + 1) * 100;
        ts.push(bf16_t(format!("{lp}.attn.wq_du.weight"), vec![q_dim, d], seed + 1));
        ts.push(bf16_t(format!("{lp}.attn.wk_dv.weight"), vec![kv_dim, d], seed + 2));
        ts.push(bf16_t(format!("{lp}.attn.wv_dv.weight"), vec![kv_dim, d], seed + 3));
        ts.push(bf16_t(format!("{lp}.attn.wo_ud.weight"), vec![d, q_dim], seed + 4));
        ts.push(bf16_t(format!("{lp}.attn.gate_attn.weight"), vec![q_dim, d], seed + 5));
        ts.push(bf16_t(format!("{lp}.attn.wr_du.weight"), vec![rel_dim, d], seed + 6));
        ts.push(bf16_t(format!("{lp}.attn.attn_sink_proj.weight"), vec![h, d], seed + 7));
        ts.push(f32_t(format!("{lp}.attn.q_l2_clip.scale"), vec![h, hd], seed + 8));
        ts.push(f32_t(format!("{lp}.attn.rel_l2_clip.scale"), vec![h, d_rel], seed + 9));
        ts.push(f32_t(format!("{lp}.attn.rel_logits_proj.proj"), vec![d_rel, e_layer], seed + 10));
        if is_swa {
            ts.push(f32_t(format!("{lp}.attn_norm.weight"), vec![d], seed + 11));
            ts.push(f32_t(format!("{lp}.attn.k_sconv.weight"), vec![kv_dim, k_conv], seed + 12));
            ts.push(f32_t(format!("{lp}.attn.v_sconv.weight"), vec![kv_dim, k_conv], seed + 13));
        } else {
            ts.push(f32_t(format!("{lp}.q_input_norm.weight"), vec![d], seed + 11));
            ts.push(f32_t(format!("{lp}.k_input_norm.weight"), vec![d], seed + 12));
            ts.push(f32_t(format!("{lp}.v_input_norm.weight"), vec![d], seed + 13));
            ts.push(bf16_t(format!("{lp}.attn.k_sconv.weight_proj"), vec![k_conv * hkv, d], seed + 14));
            ts.push(bf16_t(format!("{lp}.attn.v_sconv.weight_proj"), vec![k_conv * hkv, d], seed + 15));
            ts.push(f32_t(format!("{lp}.attn.k_sconv.static_w"), vec![k_conv, kv_dim], seed + 16));
            ts.push(f32_t(format!("{lp}.attn.v_sconv.static_w"), vec![k_conv, kv_dim], seed + 17));
        }
        ts.push(f32_t(format!("{lp}.attn_sconv.weight"), vec![d, k_conv], seed + 18));
        ts.push(f32_t(format!("{lp}.mlp_sconv.weight"), vec![d, k_conv], seed + 19));
        if i > 0 {
            ts.push(f32_t(format!("{p}attn_res.attn_queries.{}", i - 1), vec![3, d], seed + 20));
        }
        ts.push(f32_t(format!("{p}attn_res.mlp_queries.{i}"), vec![1, d], seed + 21));
        ts.push(f32_t(format!("{lp}.mlp_norm.weight"), vec![d], seed + 22));
        ts.push(bf16_t(format!("{lp}.mlp.gate.weight"), vec![e, d], seed + 23));
        ts.push(bf16_t(format!("{lp}.mlp.experts.w13_weight"), vec![e, 2 * im, d], seed + 24));
        ts.push(bf16_t(format!("{lp}.mlp.experts.w2_weight"), vec![e, d, im], seed + 25));
    }
    ts.push(f32_t(format!("{p}middle_cycle_cross_pass_queries"), vec![2, d], 900));
    ts.push(f32_t(format!("{p}middle_cycle_cross_pass_kv_queries"), vec![2, d], 901));
    for (ci, name) in ["attn", "k", "v", "mlp"].iter().enumerate() {
        let base = 910 + (ci as u32) * 10;
        let cp = format!("{p}layers.1.controllers.{name}");
        ts.push(bf16_t(format!("{cp}.down_weight"), vec![gate_rank, 2 * d], base));
        ts.push(bf16_t(format!("{cp}.gain_weight"), vec![d, gate_rank], base + 1));
        ts.push(bf16_t(format!("{cp}.forget_weight"), vec![d, gate_rank], base + 2));
    }
    let raw: Vec<(&str, &str, &[usize], &[u8])> =
        ts.iter().map(|(n, dt, sh, b)| (n.as_str(), *dt, sh.as_slice(), b.as_slice())).collect();
    std::fs::write(
        dir.join("model.safetensors"),
        safetensors::encode_raw_safetensors(&raw, &[("format", "pt")]).unwrap(),
    )
    .unwrap();
}

#[test]
fn inkling2_loop_cov_build_exact_0ulp_parity_and_refusals() {
    let _g = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let work = TmpPath::dir("wsp-ink2-cov", "work");
    let ink_dir = work.join("ink2");
    write_tiny_inkling2_loop_hf(&ink_dir);

    let m_cpu = LlamaModel::load(&ink_dir, Device::Cpu).unwrap();
    let m_gpu = LlamaModel::load(&ink_dir, Device::Gpu).unwrap();
    assert!(m_cpu.layers.is_empty(), "Inkling 2 keeps blocks in model.inkling2, not model.layers");
    assert_eq!(m_cpu.inkling2.as_ref().unwrap().layers.len(), 2);

    let toks: Vec<u32> = vec![1, 4, 7, 10, 13, 16, 19, 22];

    // Dense mode and out-of-range layers fail closed.
    let bad_dense = CovBuildConfig { target_mode: CovTargetMode::Dense, skip_preflight: true, ..Default::default() };
    assert!(matches!(
        build_cov_cache(&m_cpu, &toks, Some(&ink_dir), &work.join("bad_d.cov"), &[], &bad_dense),
        Err(Error::InvalidArgument(ref s)) if s.contains("--target dense refused on Inkling 2")
    ));
    let bad_layer = CovBuildConfig { layers: Some(vec![2]), skip_preflight: true, ..Default::default() };
    assert!(matches!(
        build_cov_cache(&m_cpu, &toks, Some(&ink_dir), &work.join("bad_l.cov"), &[], &bad_layer),
        Err(Error::InvalidArgument(ref s)) if s.contains("layer 2 out of range for model with 2 layers")
    ));

    // Build .cov across all physical layers (`layers: None`) on both CPU and GPU.
    let cfg = CovBuildConfig {
        target_mode: CovTargetMode::Auto,
        layers: None,
        layer_chunk: Some(1),
        ctx: 4,
        max_tokens: None,
        strip_budget_override: None,
        skip_preflight: true,
    };
    let cov_cpu = work.join("ink2_cpu.cov");
    let cov_gpu = work.join("ink2_gpu.cov");
    let cov_gpu_c2 = work.join("ink2_gpu_c2.cov");
    let rep_c = build_cov_cache(&m_cpu, &toks, Some(&ink_dir), &cov_cpu, &[], &cfg).unwrap();
    let rep_g = build_cov_cache(&m_gpu, &toks, Some(&ink_dir), &cov_gpu, &[], &cfg).unwrap();
    let cfg_c2 = CovBuildConfig { layer_chunk: Some(2), ..cfg };
    let rep_g2 = build_cov_cache(&m_gpu, &toks, Some(&ink_dir), &cov_gpu_c2, &[], &cfg_c2).unwrap();
    assert_eq!(rep_c.header.entries.len(), 4); // 2 physical layers * 2 experts
    assert_eq!(rep_g.header.entries.len(), 4);
    assert_eq!(rep_g2.header.entries.len(), 4);

    let rc = CovCacheReader::open(&cov_cpu).unwrap();
    let rg = CovCacheReader::open(&cov_gpu).unwrap();
    let rg2 = CovCacheReader::open(&cov_gpu_c2).unwrap();
    let w0 = &m_cpu.w0_identity().unwrap().w0_sha256;
    rc.verify_w0_sha256(w0).unwrap();
    rg.verify_w0_sha256(w0).unwrap();
    rg.verify_corpus_sha256(&cov_corpus_sha256(&toks, 4, None)).unwrap();

    let mut l1_diag_sum = 0.0_f64;
    for l in 0..2 {
        for e in 0..2 {
            let gc = rc.load_entry(l, "moe_down", Some(e), 16).unwrap();
            let gg = rg.load_entry(l, "moe_down", Some(e), 16).unwrap();
            let gg2 = rg2.load_entry(l, "moe_down", Some(e), 16).unwrap();
            assert_eq!(tile_bits(&gc), tile_bits(&gg), "Inkling2 cov layer {l} expert {e} GPU == CPU 0-ULP");
            assert_eq!(tile_bits(&gg), tile_bits(&gg2), "Inkling2 cov layer {l} expert {e} chunk1 == chunk2 0-ULP");
            if l == 1 {
                for i in 0..16 {
                    l1_diag_sum += gc.tile(0, 0)[i * reference::cholesky::NB + i];
                }
            }
        }
    }
    assert!(l1_diag_sum > 0.0, "looped physical layer 1 must accumulate non-zero covariance");
}

fn write_tiny_gemma4_e2b_st(dir: &Path, seed: u64) {
    let (nl, sh, d, fi, nh, hkv, hd_s, hd_g, swa_w, v, d_ple) = (4usize, 2, 32, 32, 4, 2, 16, 32, 4, 32, 8);
    let types = [r#""sliding_attention""#, r#""full_attention""#, r#""sliding_attention""#, r#""full_attention""#].join(",");
    let cfg = format!(
        r#"{{"model_type":"gemma4","text_config":{{"model_type":"gemma4_text","hidden_size":{d},"num_hidden_layers":{nl},"num_attention_heads":{nh},"num_key_value_heads":{hkv},"num_global_key_value_heads":{hkv},"head_dim":{hd_s},"global_head_dim":{hd_g},"intermediate_size":{fi},"vocab_size":{v},"rms_norm_eps":1e-6,"sliding_window":{swa_w},"layer_types":[{types}],"attention_k_eq_v":true,"hidden_size_per_layer_input":{d_ple},"vocab_size_per_layer_input":{v},"num_kv_shared_layers":{sh},"use_double_wide_mlp":true,"final_logit_softcapping":30.0,"tie_word_embeddings":true,"rope_parameters":{{"sliding_attention":{{"rope_theta":10000.0}},"full_attention":{{"rope_theta":1000000.0,"partial_rotary_factor":0.25}}}}}}}}"#
    );
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join("config.json"), cfg).unwrap();
    write_tiny_tokenizer(dir, v);
    let mut s = seed;
    let mut ts: Vec<(String, Array)> = Vec::new();
    let mut push = |name: String, shape: &[usize], scale: f32, center: f32, dt: Dtype| {
        s = s.wrapping_add(29);
        let vals = prng_vals(shape.iter().product(), s, scale, center);
        ts.push((name, Array::from_slice(&vals, shape, Device::Cpu).unwrap().astype(dt)));
    };
    let p = "model.language_model.";
    push(format!("{p}embed_tokens.weight"), &[v, d], 0.2, 0.0, Dtype::BF16);
    push(format!("{p}embed_tokens_per_layer.weight"), &[v, nl * d_ple], 0.2, 0.0, Dtype::BF16);
    push(format!("{p}per_layer_model_projection.weight"), &[nl * d_ple, d], 0.15, 0.0, Dtype::BF16);
    push(format!("{p}per_layer_projection_norm.weight"), &[d_ple], 0.1, 1.0, Dtype::BF16);
    for i in 0..nl {
        let l = format!("{p}layers.{i}");
        let is_swa = i % 2 == 0;
        let hd = if is_swa { hd_s } else { hd_g };
        let lfi = if i >= nl - sh { fi * 2 } else { fi };
        for nm in ["input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"] {
            push(format!("{l}.{nm}.weight"), &[d], 0.1, 1.0, Dtype::BF16);
        }
        push(format!("{l}.self_attn.q_proj.weight"), &[nh * hd, d], 0.12, 0.0, Dtype::BF16);
        push(format!("{l}.self_attn.o_proj.weight"), &[d, nh * hd], 0.12, 0.0, Dtype::BF16);
        push(format!("{l}.self_attn.q_norm.weight"), &[hd], 0.1, 1.0, Dtype::BF16);
        if i < nl - sh {
            push(format!("{l}.self_attn.k_proj.weight"), &[hkv * hd, d], 0.12, 0.0, Dtype::BF16);
            push(format!("{l}.self_attn.k_norm.weight"), &[hd], 0.1, 1.0, Dtype::BF16);
            if is_swa {
                push(format!("{l}.self_attn.v_proj.weight"), &[hkv * hd, d], 0.12, 0.0, Dtype::BF16);
            }
        }
        for (nm, sh_w) in [("gate_proj", [lfi, d]), ("up_proj", [lfi, d]), ("down_proj", [d, lfi])] {
            push(format!("{l}.mlp.{nm}.weight"), &sh_w, 0.12, 0.0, Dtype::BF16);
        }
        push(format!("{l}.layer_scalar"), &[1], 0.0, 0.9, Dtype::F32);
        push(format!("{l}.per_layer_input_gate.weight"), &[d_ple, d], 0.1, 0.0, Dtype::BF16);
        push(format!("{l}.per_layer_projection.weight"), &[d, d_ple], 0.1, 0.0, Dtype::BF16);
        push(format!("{l}.post_per_layer_input_norm.weight"), &[d], 0.1, 1.0, Dtype::BF16);
    }
    push(format!("{p}norm.weight"), &[d], 0.1, 1.0, Dtype::BF16);
    let refs: Vec<(&str, &Array)> = ts.iter().map(|(n, a)| (n.as_str(), a)).collect();
    safetensors::save(dir.join("model.safetensors"), &refs, &[("format", "pt")]).unwrap();
}

#[test]
fn gemma4_e2b_ple_shared_kv_probes_0ulp_vs_exact_forward_and_image_refusal() {
    let _g = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let work = TmpPath::dir("wsp-g4-e2b-probes", "work");
    let st_dir = work.join("e2b");
    write_tiny_gemma4_e2b_st(&st_dir, 0x2026_0001);

    let mut mg = LlamaModel::load(&st_dir, Device::Gpu).unwrap();
    let mc = LlamaModel::load(&st_dir, Device::Cpu).unwrap();
    assert!(mg.gemma4.as_ref().unwrap().config.has_ple_or_kv_sharing());

    let toks = [2u32, 5, 9, 13, 17, 21];
    let all_layers = [0usize, 1, 2, 3];

    // 1. All 3 probes match 0-ULP GPU == CPU, 0-ULP across flush boundaries (1 vs 4), and independent of ExecMode::Fast.
    let aw_c = mc.attention_weights_at(&toks, &all_layers, &[0, 2, 5], 1).unwrap();
    let aw_g1 = mg.attention_weights_at(&toks, &all_layers, &[0, 2, 5], 1).unwrap();
    let aw_g4 = mg.attention_weights_at(&toks, &all_layers, &[0, 2, 5], 4).unwrap();
    mg.exec_mode = ExecMode::Fast;
    let aw_gf = mg.attention_weights_at(&toks, &all_layers, &[0, 2, 5], 1).unwrap();
    mg.exec_mode = ExecMode::Exact;
    for l in 0..4 {
        let bc = aw_c[l].as_ref().unwrap().weights.to_bits().unwrap();
        assert_eq!(bc, aw_g1[l].as_ref().unwrap().weights.to_bits().unwrap(), "attn_weights L{l} GPU==CPU");
        assert_eq!(bc, aw_g4[l].as_ref().unwrap().weights.to_bits().unwrap(), "attn_weights L{l} flush1==flush4");
        assert_eq!(bc, aw_gf[l].as_ref().unwrap().weights.to_bits().unwrap(), "attn_weights L{l} Exact==Fast");
    }

    let ao_c = mc.attention_o_inputs_at(&toks, &all_layers, Some(&[1, 4]), 1).unwrap();
    let ao_g1 = mg.attention_o_inputs_at(&toks, &all_layers, Some(&[1, 4]), 1).unwrap();
    let ao_g4 = mg.attention_o_inputs_at(&toks, &all_layers, Some(&[1, 4]), 4).unwrap();
    for l in 0..4 {
        let bc = ao_c[l].as_ref().unwrap().o_input.to_bits().unwrap();
        assert_eq!(bc, ao_g1[l].as_ref().unwrap().o_input.to_bits().unwrap(), "attn_o_inputs L{l} GPU==CPU");
        assert_eq!(bc, ao_g4[l].as_ref().unwrap().o_input.to_bits().unwrap(), "attn_o_inputs L{l} flush1==flush4");
    }

    let mp_c = mc.mlp_activations_at(&toks, &all_layers, None, 1).unwrap();
    let mp_g1 = mg.mlp_activations_at(&toks, &all_layers, None, 1).unwrap();
    let mp_g4 = mg.mlp_activations_at(&toks, &all_layers, None, 4).unwrap();
    for l in 0..4 {
        let MlpActivationKind::Dense { act: ac } = &mp_c[l].kind else { panic!("expected Dense tap") };
        let MlpActivationKind::Dense { act: ag1 } = &mp_g1[l].kind else { panic!("expected Dense tap") };
        let MlpActivationKind::Dense { act: ag4 } = &mp_g4[l].kind else { panic!("expected Dense tap") };
        let expected_w = if l >= 2 { 64 } else { 32 }; // double-wide MLP on shared layers 2, 3
        assert_eq!(ac.shape(), &[toks.len(), expected_w]);
        assert_eq!(ac.to_bits().unwrap(), ag1.to_bits().unwrap(), "mlp_act L{l} GPU==CPU");
        assert_eq!(ac.to_bits().unwrap(), ag4.to_bits().unwrap(), "mlp_act L{l} flush1==flush4");
    }

    // 2. Direct 0-ULP parity vs `gemma4.rs` Exact forward on shared-KV + PLE layer 3:
    //    Reconstruct layer-3 output from `mlp_activations_at` + `attention_o_inputs_at` + `hidden_states_at` (layer 2)
    //    and compare 0-ULP against `mg.hidden_states(&toks)`!
    let hs_l2 = mg.hidden_states_at(&toks, &[2]).unwrap().pop().unwrap().try_reshape(&[1, toks.len(), 32]).unwrap();
    let ao_l3 = mg.attention_o_inputs_at(&toks, &[3], None, 1).unwrap().pop().unwrap().unwrap().o_input;
    let MlpActivationKind::Dense { act: act_l3 } = &mp_g1[3].kind else { unreachable!() };
    let g4 = mg.gemma4.as_ref().unwrap();
    let gl3 = &g4.layers[3];
    let blk3 = &mg.layers[3];
    let rustymetal::nn::Mixer::Attention(a3) = &blk3.mixer else { unreachable!() };
    let rustymetal::nn::FeedForward::Dense(mlp3) = &blk3.mlp else { unreachable!() };
    let yo3 = a3.o.forward_with(&ao_l3.try_reshape(&[1, toks.len(), 128]).unwrap(), rustymetal::MatmulImpl::Exact).unwrap();
    let u3 = hs_l2.try_binary(&gl3.post_attn_norm.forward(&yo3).unwrap(), rustymetal::BinaryOp::Add).unwrap();
    let yd3 = mlp3.down.forward_with(&act_l3.try_reshape(&[1, toks.len(), 64]).unwrap(), rustymetal::MatmulImpl::Exact).unwrap();
    let y_ffn3 = gl3.post_ffn_norm.forward(&yd3).unwrap();
    let mut z3 = u3.try_binary(&y_ffn3, rustymetal::BinaryOp::Add).unwrap();
    // Apply Stage A + Stage B PLE at layer 3 + layer_output_scale.
    let ple = g4.ple.as_ref().unwrap();
    let emb = mg.embed.forward(&toks, Device::Gpu).unwrap().try_reshape(&[1, toks.len(), 32]).unwrap();
    let dt = emb.dtype();
    let x0 = emb
        .try_astype(Dtype::F32).unwrap()
        .try_binary(&Array::scalar(reference::ops::sqrt(32.0), Device::Gpu).unwrap(), rustymetal::BinaryOp::Mul).unwrap()
        .try_astype(dt).unwrap();
    let t_all = ple.table.gather_tokens(&toks, 1, 4, ple.dim, Some(ple.s_p), dt, Device::Gpu).unwrap();
    let proj = ple.model_projection.forward_with(&x0, rustymetal::MatmulImpl::Exact).unwrap().try_reshape(&[1, toks.len(), 4, ple.dim]).unwrap();
    let proj_s = proj.try_astype(Dtype::F32).unwrap().try_binary(&Array::scalar(ple.s_ctx, Device::Gpu).unwrap(), rustymetal::BinaryOp::Mul).unwrap().try_astype(dt).unwrap();
    let ctx = ple.projection_norm.forward(&proj_s).unwrap();
    let ple_all = ctx.try_astype(Dtype::F32).unwrap().try_binary(&t_all.try_astype(Dtype::F32).unwrap(), rustymetal::BinaryOp::Add).unwrap().try_binary(&Array::scalar(ple.s_comb, Device::Gpu).unwrap(), rustymetal::BinaryOp::Mul).unwrap().try_astype(dt).unwrap();
    let lple3 = gl3.ple.as_ref().unwrap();
    let ple_3 = ple_all.try_slice(2, 3, 4).unwrap().try_reshape(&[1, toks.len(), 8]).unwrap();
    let gated3 = rustymetal::gemma4::geglu(&lple3.input_gate.forward_with(&z3, rustymetal::MatmulImpl::Exact).unwrap(), &ple_3).unwrap();
    let p_norm3 = lple3.post_norm.forward(&lple3.projection.forward_with(&gated3, rustymetal::MatmulImpl::Exact).unwrap()).unwrap();
    z3 = z3.try_binary(&p_norm3, rustymetal::BinaryOp::Add).unwrap();
    z3 = z3.try_astype(Dtype::F32).unwrap().try_binary(gl3.layer_output_scale.as_ref().unwrap(), rustymetal::BinaryOp::Mul).unwrap().try_astype(dt).unwrap();
    let exact_final = mg.hidden_states(&toks).unwrap();
    assert_eq!(
        z3.try_reshape(&[toks.len(), 32]).unwrap().to_bits().unwrap(),
        exact_final.to_bits().unwrap(),
        "Gemma 4 E2B shared-KV + PLE probe reconstruction must match gemma4.rs Exact forward 0-ULP"
    );

    // 3. Gemma 4 E2B double-wide PLE + shared-KV `build_cov_cache` matches 0-ULP GPU == CPU.
    let cov_cfg = CovBuildConfig { target_mode: CovTargetMode::Dense, layer_chunk: Some(1), ctx: 6, skip_preflight: true, ..Default::default() };
    let (g4_cov_c, g4_cov_g) = (work.join("g4_cpu.cov"), work.join("g4_gpu.cov"));
    build_cov_cache(&mc, &toks, Some(&st_dir), &g4_cov_c, &[], &cov_cfg).unwrap();
    build_cov_cache(&mg, &toks, Some(&st_dir), &g4_cov_g, &[], &cov_cfg).unwrap();
    let (rc4, rg4) = (CovCacheReader::open(&g4_cov_c).unwrap(), CovCacheReader::open(&g4_cov_g).unwrap());
    for l in 0..4 {
        let dim = if l >= 2 { 64 } else { 32 };
        assert_eq!(
            tile_bits(&rc4.load_entry(l, "dense_mlp", None, dim).unwrap()),
            tile_bits(&rg4.load_entry(l, "dense_mlp", None, dim).unwrap()),
            "Gemma 4 E2B cov layer {l} GPU == CPU 0-ULP"
        );
    }

    // 4. Verbatim image-token probe refusal preserved on Gemma 4 E2B.
    mg.media = Some(Arc::new(MediaStore::new(4, 1 << 20)));
    let embeds = Array::from_slice(&[0.1f32; 64], &[2, 32], Device::Gpu).unwrap().astype(Dtype::BF16);
    let img_ids = mg
        .media
        .as_ref()
        .unwrap()
        .get_or_encode([7u8; 32], || Ok(ImageEmbedding { embeds, nx: 2, ny: 1 }))
        .unwrap()
        .token_ids();
    let img_toks = [2u32, img_ids[0], img_ids[1], 5];
    let want = "attention/MLP probes are not supported on Gemma 4 inputs with image tokens";
    assert_eq!(err_msg(mg.attention_weights_at(&img_toks, &[0], &[0], 1).err().unwrap()), want);
    assert_eq!(err_msg(mg.attention_o_inputs_at(&img_toks, &[0], None, 1).err().unwrap()), want);
    assert_eq!(err_msg(mg.mlp_activations_at(&img_toks, &[0], None, 1).err().unwrap()), want);
}

fn write_tiny_gemma4_e2b_gguf(path: &Path) {
    let (nl, sh, d, fi, nh, hkv, hd_s, hd_g, v, dp) = (4usize, 2, 32, 32, 4, 2, 16, 32, 32, 8);
    let g = |s: &str, val: Value| (format!("gemma4.{s}"), val);
    let ffn_arr = Value::Array(ArrayValue::I32(vec![fi as i32, fi as i32, (2 * fi) as i32, (2 * fi) as i32]));
    let md = vec![
        ("general.architecture".into(), Value::String("gemma4".into())),
        ("general.name".into(), Value::String("g4-e2b-tiny".into())),
        g("block_count", Value::U32(nl as u32)),
        g("context_length", Value::U32(256)),
        g("embedding_length", Value::U32(d as u32)),
        g("feed_forward_length", ffn_arr),
        g("attention.head_count", Value::U32(nh as u32)),
        g("attention.head_count_kv", Value::Array(ArrayValue::U32(vec![hkv as u32, hkv as u32, 0, 0]))),
        g("attention.key_length", Value::U32(hd_g as u32)),
        g("attention.value_length", Value::U32(hd_g as u32)),
        g("attention.key_length_swa", Value::U32(hd_s as u32)),
        g("attention.value_length_swa", Value::U32(hd_s as u32)),
        g("attention.sliding_window", Value::U32(4)),
        g("attention.sliding_window_pattern", Value::Array(ArrayValue::Bool(vec![true, false, true, false]))),
        g("attention.shared_kv_layers", Value::U32(sh as u32)),
        g("attention.layer_norm_rms_epsilon", Value::F32(1e-6)),
        g("rope.freq_base", Value::F32(1_000_000.0)),
        g("rope.freq_base_swa", Value::F32(10_000.0)),
        g("final_logit_softcapping", Value::F32(30.0)),
        g("embedding_length_per_layer_input", Value::U32(dp as u32)),
        g("vocab_size", Value::U32(v as u32)),
    ];
    let mut s = 9001u64;
    let mut entries: Vec<(TensorSpec, Vec<u8>)> = Vec::new();
    let mut add = |name: String, dims: Vec<usize>, scale: f32, center: f32| {
        s = s.wrapping_add(37);
        let bytes: Vec<u8> = prng_vals(dims.iter().product(), s, scale, center)
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        entries.push((TensorSpec { name, ty: GgmlType::F32, dims }, bytes));
    };
    add("token_embd.weight".into(), vec![d, v], 0.2, 0.0);
    add("per_layer_token_embd.weight".into(), vec![nl * dp, v], 0.2, 0.0);
    add("per_layer_model_proj.weight".into(), vec![d, nl * dp], 0.15, 0.0);
    add("per_layer_proj_norm.weight".into(), vec![dp], 0.1, 1.0);
    add("output_norm.weight".into(), vec![d], 0.1, 1.0);
    for i in 0..nl {
        let is_swa = i % 2 == 0;
        let hd = if is_swa { hd_s } else { hd_g };
        let lfi = if i >= nl - sh { fi * 2 } else { fi };
        for nm in ["attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm"] {
            add(format!("blk.{i}.{nm}.weight"), vec![d], 0.1, 1.0);
        }
        add(format!("blk.{i}.attn_q.weight"), vec![d, nh * hd], 0.12, 0.0);
        add(format!("blk.{i}.attn_output.weight"), vec![nh * hd, d], 0.12, 0.0);
        add(format!("blk.{i}.attn_q_norm.weight"), vec![hd], 0.1, 1.0);
        if i < nl - sh {
            add(format!("blk.{i}.attn_k.weight"), vec![d, hkv * hd], 0.12, 0.0);
            add(format!("blk.{i}.attn_k_norm.weight"), vec![hd], 0.1, 1.0);
            if is_swa {
                add(format!("blk.{i}.attn_v.weight"), vec![d, hkv * hd], 0.12, 0.0);
            }
        }
        add(format!("blk.{i}.ffn_gate.weight"), vec![d, lfi], 0.12, 0.0);
        add(format!("blk.{i}.ffn_up.weight"), vec![d, lfi], 0.12, 0.0);
        add(format!("blk.{i}.ffn_down.weight"), vec![lfi, d], 0.12, 0.0);
        add(format!("blk.{i}.layer_output_scale.weight"), vec![1], 0.0, 0.9);
        add(format!("blk.{i}.inp_gate.weight"), vec![d, dp], 0.1, 0.0);
        add(format!("blk.{i}.proj.weight"), vec![dp, d], 0.1, 0.0);
        add(format!("blk.{i}.post_norm.weight"), vec![d], 0.1, 1.0);
    }
    let specs: Vec<TensorSpec> = entries.iter().map(|(sp, _)| sp.clone()).collect();
    let mut w = GgufWriter::new(std::fs::File::create(path).unwrap(), &md, specs).unwrap();
    for (_, b) in &entries {
        w.write_tensor(b).unwrap();
    }
    w.finish().unwrap();
}

#[test]
fn gemma4_e2b_ple_damp_ple_rows_edit_rollback_replay_and_gguf_refusal_0ulp() {
    let _g = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let work = TmpPath::dir("wsp-g4-e2b-edit", "work");
    let st_dir = work.join("e2b_st");
    write_tiny_gemma4_e2b_st(&st_dir, 0x2026_0002);

    let toks = [2u32, 5, 9, 13];
    let mut mg = LlamaModel::load(&st_dir, Device::Gpu).unwrap();
    let mut mc = LlamaModel::load(&st_dir, Device::Cpu).unwrap();
    let base_g = mg.logits_from_hidden(&mg.hidden_states(&toks).unwrap()).unwrap().to_bits().unwrap();
    let base_c = mc.logits_from_hidden(&mc.hidden_states(&toks).unwrap()).unwrap().to_bits().unwrap();
    assert_eq!(base_g, base_c);

    detach_mapped_float_wsp_targets(&mut mg).unwrap();
    detach_mapped_float_wsp_targets(&mut mc).unwrap();
    let mut sg = WeightEditSession::new(&mg).unwrap();
    let mut sc = WeightEditSession::new(&mc).unwrap();
    sg.snapshot();
    sc.snapshot();

    let sha = mg.gemma4.as_ref().unwrap().ple.as_ref().unwrap().table.shard_header_sha256().unwrap_or("").to_string();
    let damp_op = EditOp::DampPleRows {
        table_id: 0,
        rows: vec![2, 5],
        scale_f32_bits: 0.25_f32.to_bits(),
        ple_shard_sha256: sha,
    };
    let mlp_op = EditOp::ProjectColumns {
        layer: 3, // shared-KV double-wide layer
        target: ColumnTarget::DenseMlp,
        cols: vec![0, 35, 63],
        dir_f32: prng_vals(32, 777, 0.5, 0.0),
        alpha: 0.5,
        norm_preserving: true,
    };
    sg.apply(&mut mg, &damp_op).unwrap();
    sc.apply(&mut mc, &damp_op).unwrap();
    let after_ple_g = mg.logits_from_hidden(&mg.hidden_states(&toks).unwrap()).unwrap().to_bits().unwrap();
    let after_ple_c = mc.logits_from_hidden(&mc.hidden_states(&toks).unwrap()).unwrap().to_bits().unwrap();
    assert_eq!(after_ple_g, after_ple_c, "DampPleRows GPU == CPU 0-ULP");
    assert_ne!(after_ple_g, base_g, "DampPleRows must change logits on damped tokens");

    // Probe reflects damped PLE overlay 0-ULP GPU == CPU.
    let MlpActivationKind::Dense { act: act_g } = &mg.mlp_activations_at(&toks, &[3], None, 1).unwrap()[0].kind else { unreachable!() };
    let MlpActivationKind::Dense { act: act_c } = &mc.mlp_activations_at(&toks, &[3], None, 1).unwrap()[0].kind else { unreachable!() };
    assert_eq!(act_g.to_bits().unwrap(), act_c.to_bits().unwrap(), "post-DampPleRows probe GPU == CPU 0-ULP");

    sg.apply(&mut mg, &mlp_op).unwrap();
    sc.apply(&mut mc, &mlp_op).unwrap();
    let ed_g = mg.logits_from_hidden(&mg.hidden_states(&toks).unwrap()).unwrap().to_bits().unwrap();
    let ed_c = mc.logits_from_hidden(&mc.hidden_states(&toks).unwrap()).unwrap().to_bits().unwrap();
    assert_eq!(ed_g, ed_c, "DampPleRows + shared-KV DenseMlp GPU == CPU 0-ULP");

    // edits.json v3 replay onto a fresh Gemma 4 E2B model matches 0-ULP.
    let edits_v3 = sg.edits_json();
    assert!(edits_v3.contains("\"schema_version\":3"));
    let mut m_rep = LlamaModel::load(&st_dir, Device::Gpu).unwrap();
    let _ = replay_edits_json(&mut m_rep, Some(&st_dir), &edits_v3).unwrap();
    assert_eq!(
        m_rep.logits_from_hidden(&m_rep.hidden_states(&toks).unwrap()).unwrap().to_bits().unwrap(),
        ed_g,
        "Gemma 4 E2B DampPleRows + DenseMlp replay 0-ULP"
    );

    // LIFO rollback restores exact 0-ULP base logits (unwinding both DenseMlp and PleTable overlay).
    sg.rollback(&mut mg).unwrap();
    assert_eq!(
        mg.logits_from_hidden(&mg.hidden_states(&toks).unwrap()).unwrap().to_bits().unwrap(),
        base_g,
        "Gemma 4 E2B LIFO rollback 0-ULP"
    );

    // CoW GGUF export preserves verbatim `PleTable(0)` Error::Unsupported refusal with zero output file.
    let gg_path = work.join("e2b.gguf");
    let gg_out = work.join("e2b_patched.gguf");
    write_tiny_gemma4_e2b_gguf(&gg_path);
    let mut mg_gg = Gguf::open(&gg_path, Device::Cpu)
        .unwrap()
        .load_model_with(GgufLoadOptions::default())
        .unwrap();
    let mut sg_gg = WeightEditSession::new(&mg_gg).unwrap();
    sg_gg.snapshot();
    sg_gg
        .apply(
            &mut mg_gg,
            &EditOp::DampPleRows {
                table_id: 0,
                rows: vec![2],
                scale_f32_bits: 0.5_f32.to_bits(),
                ple_shard_sha256: String::new(),
            },
        )
        .unwrap();
    let gg_err = err_msg(save_patched_gguf_cow(&gg_path, &gg_out, &mg_gg, &sg_gg).unwrap_err());
    assert_eq!(gg_err, "save_patched_gguf_cow: host-only PleTable(0) cannot be exported into GGUF");
    assert!(!gg_out.exists(), "refused GGUF export must not create output file");
}
