//! Fix Packet Round 1 regression tests for `wsp-arch-hygiene-and-gemma4-ple`:
//! 1. Shared-KV-without-PLE Gemma 4 keeps directional `ProjectColumns` and MGS basis enabled.
//! 2. All-quantized Gemma 4 PLE `ModelFingerprint` (`ple_overlay_ids`) rejects cross-session
//!    `apply` & `rollback` across independent loads and fresh `PleTable` replacement.
//! 3. Inkling 2 `cov_build` refuses active thread-local IA³ override pre-probe/pre-write AND
//!    matches an independent multi-visit T0 `f64` oracle with nontrivial routing weights (`!= 1.0`).
//! 4. 2-layer mixed singular/plural `shared_expert` / `shared_experts` checkpoint preserves exact
//!    per-layer names in both `edits.json` and `session.json` plus `0-ULP` patched reload.

use crate::tmp_path::TmpPath;
use crate::{err_msg, write_tiny_tokenizer};
use reference::cholesky::NB;
use reference::fp::f32_to_bf16;
use rustymetal::finetune::{PatchOpts, save_patched_safetensors};
use rustymetal::gguf::{ArrayValue, GgmlType, Gguf, GgufLoadOptions, Value};
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use rustymetal::inkling2::{WspProbeTarget, probe_inkling2_step};
use rustymetal::lora::{Ia3Config, LoraAdapter, override_adapter};
use rustymetal::nn::LlamaModel;
use rustymetal::ple::PleTable;
use rustymetal::wsp::report::{collect_patched_tensors, replay_edits_json};
use rustymetal::wsp::{
    ColumnTarget, CovBuildConfig, CovCacheReader, CovTargetMode, EditOp, TensorTarget,
    WeightEditSession, build_cov_cache, detach_mapped_float_wsp_targets, has_any_float_wsp_target,
};
use rustymetal::{Array, Device, Dtype, safetensors};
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

fn encode_q8_0(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity((vals.len() / 32) * 34);
    for blk in vals.as_chunks::<32>().0 {
        let max_a = reference::check::max_finite_f32(blk.iter().map(|&v| v.abs()));
        let d = max_a / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        let d16 = reference::dtype::Dtype::F16.store(d) as u16;
        out.extend_from_slice(&d16.to_le_bytes());
        for &v in blk {
            out.push(((v * id).round().clamp(-127.0, 127.0) as i8) as u8);
        }
    }
    out
}

fn write_gemma4_shared_kv_no_ple(dir: &Path, seed: u64) {
    let (nl, sh, d, fi, nh, hkv, hd_s, hd_g, swa_w, v) = (4usize, 2, 32, 32, 4, 2, 16, 32, 4, 32);
    let types = [r#""sliding_attention""#, r#""full_attention""#, r#""sliding_attention""#, r#""full_attention""#].join(",");
    let cfg = format!(
        r#"{{"model_type":"gemma4","text_config":{{"model_type":"gemma4_text","hidden_size":{d},"num_hidden_layers":{nl},"num_attention_heads":{nh},"num_key_value_heads":{hkv},"num_global_key_value_heads":{hkv},"head_dim":{hd_s},"global_head_dim":{hd_g},"intermediate_size":{fi},"vocab_size":{v},"rms_norm_eps":1e-6,"sliding_window":{swa_w},"layer_types":[{types}],"attention_k_eq_v":true,"hidden_size_per_layer_input":0,"num_kv_shared_layers":{sh},"use_double_wide_mlp":true,"final_logit_softcapping":30.0,"tie_word_embeddings":true,"rope_parameters":{{"sliding_attention":{{"rope_theta":10000.0}},"full_attention":{{"rope_theta":1000000.0,"partial_rotary_factor":0.25}}}}}}}}"#
    );
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join("config.json"), cfg).unwrap();
    write_tiny_tokenizer(dir, v);
    let mut s = seed;
    let mut ts: Vec<(String, Array)> = Vec::new();
    let mut push = |name: String, shape: &[usize], scale: f32, center: f32, dt: Dtype| {
        s = s.wrapping_add(23);
        let vals = prng_vals(shape.iter().product(), s, scale, center);
        ts.push((name, Array::from_slice(&vals, shape, Device::Cpu).unwrap().astype(dt)));
    };
    let p = "model.language_model.";
    push(format!("{p}embed_tokens.weight"), &[v, d], 0.2, 0.0, Dtype::BF16);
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
    }
    push(format!("{p}norm.weight"), &[d], 0.1, 1.0, Dtype::BF16);
    let refs: Vec<(&str, &Array)> = ts.iter().map(|(n, a)| (n.as_str(), a)).collect();
    safetensors::save(dir.join("model.safetensors"), &refs, &[("format", "pt")]).unwrap();
}

#[test]
fn gemma4_shared_kv_without_ple_allows_directional_edits_and_mgs() {
    let _g = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let work = TmpPath::dir("wsp-g4-kv-nople", "work");
    let st_dir = work.join("kv_nople");
    write_gemma4_shared_kv_no_ple(&st_dir, 0x3333);

    let toks = [2u32, 5, 9, 13];
    let mut mg = LlamaModel::load(&st_dir, Device::Gpu).unwrap();
    let mut mc = LlamaModel::load(&st_dir, Device::Cpu).unwrap();
    assert!(mg.gemma4.as_ref().unwrap().config.has_ple_or_kv_sharing());
    assert!(mg.gemma4.as_ref().unwrap().ple.is_none());

    let base_g = mg.logits_from_hidden(&mg.hidden_states(&toks).unwrap()).unwrap().to_bits().unwrap();
    detach_mapped_float_wsp_targets(&mut mg).unwrap();
    detach_mapped_float_wsp_targets(&mut mc).unwrap();
    let mut sg = WeightEditSession::new(&mg).unwrap();
    let mut sc = WeightEditSession::new(&mc).unwrap();
    sg.snapshot();
    sc.snapshot();

    let d_prot = prng_vals(32, 101, 0.5, 0.0).into_iter().map(f64::from).collect::<Vec<_>>();
    let d_cand = prng_vals(32, 202, 0.5, 0.0).into_iter().map(f64::from).collect::<Vec<_>>();
    sg.seed_protected_ffn_direction(3, &d_prot).unwrap();
    sc.seed_protected_ffn_direction(3, &d_prot).unwrap();
    let p_g = sg.project_candidate(3, TensorTarget::SharedDown, &d_cand).unwrap();
    let c_g = sg.commit_direction(3, TensorTarget::SharedDown, &d_cand).unwrap();
    let c_c = sc.commit_direction(3, TensorTarget::SharedDown, &d_cand).unwrap();
    assert_eq!(p_g, c_g);
    assert_eq!(c_g, c_c);

    let op = EditOp::ProjectColumns {
        layer: 3,
        target: ColumnTarget::DenseMlp,
        cols: vec![0, 35, 63],
        dir_f32: c_g.iter().map(|&x| x as f32).collect(),
        alpha: 0.5,
        norm_preserving: true,
    };
    sg.apply(&mut mg, &op).unwrap();
    sc.apply(&mut mc, &op).unwrap();
    let ed_g = mg.logits_from_hidden(&mg.hidden_states(&toks).unwrap()).unwrap().to_bits().unwrap();
    let ed_c = mc.logits_from_hidden(&mc.hidden_states(&toks).unwrap()).unwrap().to_bits().unwrap();
    assert_eq!(ed_g, ed_c, "shared-KV-only Gemma 4 directional edit GPU == CPU 0-ULP");
    assert_ne!(ed_g, base_g);

    sg.rollback(&mut mg).unwrap();
    assert_eq!(mg.logits_from_hidden(&mg.hidden_states(&toks).unwrap()).unwrap().to_bits().unwrap(), base_g);
}

fn write_all_quant_gemma4_ple_gguf(path: &Path) {
    let (nl, sh, d, fi, nh, hkv, hd_s, hd_g, v, dp) = (4usize, 2, 64, 64, 2, 1, 32, 32, 32, 32);
    let g = |s: &str, val: Value| (format!("gemma4.{s}"), val);
    let ffn_arr = Value::Array(ArrayValue::I32(vec![fi as i32, fi as i32, (2 * fi) as i32, (2 * fi) as i32]));
    let md = vec![
        ("general.architecture".into(), Value::String("gemma4".into())),
        g("block_count", Value::U32(nl as u32)),
        g("context_length", Value::U32(128)),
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
    let mut s = 5501u64;
    let mut entries: Vec<(TensorSpec, Vec<u8>)> = Vec::new();
    let mut add = |name: String, ty: GgmlType, dims: Vec<usize>, scale: f32, center: f32| {
        s = s.wrapping_add(19);
        let vals = prng_vals(dims.iter().product(), s, scale, center);
        let bytes = match ty {
            GgmlType::F32 => vals.into_iter().flat_map(f32::to_le_bytes).collect(),
            GgmlType::Q8_0 => encode_q8_0(&vals),
            _ => unreachable!(),
        };
        entries.push((TensorSpec { name, ty, dims }, bytes));
    };
    add("token_embd.weight".into(), GgmlType::Q8_0, vec![d, v], 0.2, 0.0);
    add("per_layer_token_embd.weight".into(), GgmlType::F32, vec![nl * dp, v], 0.2, 0.0);
    add("per_layer_model_proj.weight".into(), GgmlType::Q8_0, vec![d, nl * dp], 0.15, 0.0);
    add("per_layer_proj_norm.weight".into(), GgmlType::F32, vec![dp], 0.1, 1.0);
    add("output_norm.weight".into(), GgmlType::F32, vec![d], 0.1, 1.0);
    for i in 0..nl {
        let is_swa = i % 2 == 0;
        let hd = if is_swa { hd_s } else { hd_g };
        let lfi = if i >= nl - sh { fi * 2 } else { fi };
        for nm in ["attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm"] {
            add(format!("blk.{i}.{nm}.weight"), GgmlType::F32, vec![d], 0.1, 1.0);
        }
        add(format!("blk.{i}.attn_q.weight"), GgmlType::Q8_0, vec![d, nh * hd], 0.12, 0.0);
        add(format!("blk.{i}.attn_output.weight"), GgmlType::Q8_0, vec![nh * hd, d], 0.12, 0.0);
        add(format!("blk.{i}.attn_q_norm.weight"), GgmlType::F32, vec![hd], 0.1, 1.0);
        if i < nl - sh {
            add(format!("blk.{i}.attn_k.weight"), GgmlType::Q8_0, vec![d, hkv * hd], 0.12, 0.0);
            add(format!("blk.{i}.attn_k_norm.weight"), GgmlType::F32, vec![hd], 0.1, 1.0);
            if is_swa {
                add(format!("blk.{i}.attn_v.weight"), GgmlType::Q8_0, vec![d, hkv * hd], 0.12, 0.0);
            }
        }
        add(format!("blk.{i}.ffn_gate.weight"), GgmlType::Q8_0, vec![d, lfi], 0.12, 0.0);
        add(format!("blk.{i}.ffn_up.weight"), GgmlType::Q8_0, vec![d, lfi], 0.12, 0.0);
        add(format!("blk.{i}.ffn_down.weight"), GgmlType::Q8_0, vec![lfi, d], 0.12, 0.0);
        add(format!("blk.{i}.layer_output_scale.weight"), GgmlType::F32, vec![1], 0.0, 0.9);
        add(format!("blk.{i}.inp_gate.weight"), GgmlType::Q8_0, vec![d, dp], 0.1, 0.0);
        add(format!("blk.{i}.proj.weight"), GgmlType::Q8_0, vec![dp, d], 0.1, 0.0);
        add(format!("blk.{i}.post_norm.weight"), GgmlType::F32, vec![d], 0.1, 1.0);
    }
    let specs: Vec<TensorSpec> = entries.iter().map(|(sp, _)| sp.clone()).collect();
    let mut w = GgufWriter::new(std::fs::File::create(path).unwrap(), &md, specs).unwrap();
    for (_, b) in &entries {
        w.write_tensor(b).unwrap();
    }
    w.finish().unwrap();
}

#[test]
fn all_quantized_gemma4_ple_fingerprint_rejects_cross_session_and_ple_replacement() {
    let _g = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let work = TmpPath::dir("wsp-g4-q8-ple-fp", "work");
    let gg = work.join("q8_e2b.gguf");
    write_all_quant_gemma4_ple_gguf(&gg);

    let mut m1 = Gguf::open(&gg, Device::Cpu).unwrap().load_model_with(GgufLoadOptions::default()).unwrap();
    let mut m2 = Gguf::open(&gg, Device::Cpu).unwrap().load_model_with(GgufLoadOptions::default()).unwrap();
    assert!(!has_any_float_wsp_target(&m1), "all-quantized GGUF has empty float weight node_ids");

    let toks = [2u32, 5, 9];
    let m2_base = m2.logits_from_hidden(&m2.hidden_states(&toks).unwrap()).unwrap().to_bits().unwrap();

    let mut sess = WeightEditSession::new(&m1).unwrap();
    sess.snapshot();
    let op = EditOp::DampPleRows {
        table_id: 0,
        rows: vec![2, 5],
        scale_f32_bits: 0.25_f32.to_bits(),
        ple_shard_sha256: String::new(),
    };
    sess.apply(&mut m1, &op).unwrap();

    // (a) Independent load m2 must reject BOTH apply and rollback from m1's session.
    let fp_needle = "WeightEditSession model fingerprint mismatch";
    assert!(err_msg(sess.apply(&mut m2, &op).unwrap_err()).contains(fp_needle));
    assert!(err_msg(sess.rollback(&mut m2).unwrap_err()).contains(fp_needle));
    assert_eq!(
        m2.logits_from_hidden(&m2.hidden_states(&toks).unwrap()).unwrap().to_bits().unwrap(),
        m2_base,
        "rejected cross-session apply/rollback must leave m2 untouched"
    );

    // (b) Replacing ONLY g4.ple.table with a fresh PleTable (keeping every other NodeId identical)
    //     must reject BOTH apply and rollback.
    let (rows, cols) = {
        let tbl = &m1.gemma4.as_ref().unwrap().ple.as_ref().unwrap().table;
        (tbl.rows(), tbl.cols())
    };
    let fresh_tbl = PleTable::from_f32(vec![0.1_f32; rows * cols], rows, cols).unwrap();
    m1.gemma4.as_mut().unwrap().ple.as_mut().unwrap().table = fresh_tbl;
    assert!(err_msg(sess.apply(&mut m1, &op).unwrap_err()).contains(fp_needle));
    assert!(err_msg(sess.rollback(&mut m1).unwrap_err()).contains(fp_needle));
}

pub(crate) fn write_tiny_inkling2_loop_hf(dir: &Path, e: usize, top_k: usize) {
    std::fs::create_dir_all(dir).unwrap();
    let (d, h, hkv, hd, d_rel, rel_ext, swa_w, k_conv) = (32, 2, 1, 16, 4, 8, 8, 4);
    let (q_dim, kv_dim, rel_dim) = (h * hd, hkv * hd, h * d_rel);
    let (im, vocab, vocab_unpad, gate_rank) = (16, 32, 28, 4);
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
    "n_routed_experts": {e}, "num_experts_per_tok": {top_k}, "n_shared_experts": 0,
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
        bf16_t(format!("{p}embed.weight"), vec![vocab, d], 11),
        f32_t(format!("{p}embed_norm.weight"), vec![d], 12),
        f32_t(format!("{p}norm.weight"), vec![d], 13),
        f32_t(format!("{p}attn_res.output_query"), vec![1, d], 14),
        bf16_t(format!("{p}unembed.weight"), vec![vocab, d], 15),
    ];
    for i in 0..2usize {
        let lp = format!("{p}layers.{i}");
        let is_swa = i == 0;
        let e_layer = if is_swa { swa_w } else { rel_ext };
        let seed = (i as u32 + 1) * 200;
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
fn inkling2_cov_build_refuses_tls_ia3_adapter_and_matches_independent_multivisit_oracle() {
    let _g = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let work = TmpPath::dir("wsp-ink2-ia3-oracle", "work");
    let ink_dir = work.join("ink2_k2");
    write_tiny_inkling2_loop_hf(&ink_dir, 4, 2);

    let m_cpu = LlamaModel::load(&ink_dir, Device::Cpu).unwrap();
    let m_gpu = LlamaModel::load(&ink_dir, Device::Gpu).unwrap();
    let toks = [1u32, 4, 7, 10];
    let cfg = CovBuildConfig {
        target_mode: CovTargetMode::Auto,
        layers: None,
        layer_chunk: Some(1),
        ctx: 4,
        max_tokens: None,
        strip_budget_override: None,
        skip_preflight: true,
    };

    // 1. Thread-local non-unit IA³ override on Inkling 2 MUST fail closed pre-probe/pre-write.
    let icfg = Ia3Config::for_model(&m_cpu.config);
    let mut ia3 = LoraAdapter::new_ia3(&m_cpu, icfg).unwrap();
    let scaled: Vec<Array> = ia3
        .params()
        .into_iter()
        .map(|p| Array::from_slice(&vec![2.5_f32; p.size()], p.shape(), p.device()).unwrap())
        .collect();
    ia3.set_params(scaled).unwrap();
    let refused_path = work.join("refused_ia3.cov");
    {
        let _guard = override_adapter(Some(Arc::new(ia3)));
        let err = err_msg(build_cov_cache(&m_cpu, &toks, Some(&ink_dir), &refused_path, &[], &cfg).unwrap_err());
        assert_eq!(
            err,
            "wsp cov-build: active LoRA/IA³ adapter override is unsupported for base-W0 covariance cache"
        );
    }
    assert!(!refused_path.exists(), "refused TLS-adapter cov_build must not create output file");

    // 2. Build base-W0 .cov and verify against independent multi-visit T0 oracle with nontrivial weights (!= 1.0).
    let cov_c = work.join("k2_cpu.cov");
    let cov_g = work.join("k2_gpu.cov");
    build_cov_cache(&m_cpu, &toks, Some(&ink_dir), &cov_c, &[], &cfg).unwrap();
    build_cov_cache(&m_gpu, &toks, Some(&ink_dir), &cov_g, &[], &cfg).unwrap();
    let rc = CovCacheReader::open(&cov_c).unwrap();
    let rg = CovCacheReader::open(&cov_g).unwrap();

    // Independent oracle via public `probe_inkling2_step` on causal prefixes `&toks[..=t]` at `query = &[t]`.
    // For Q = 1: `moe_uncond_mean[e] = w_eff_e * act_e`, so `w_eff_e * act_e * act_e^T = (m_e * m_e^T) / w_eff_e`.
    let im = 16usize;
    let mut ref_l1_both = vec![vec![0.0_f64; im * im]; 4];
    let mut ref_l1_slot1_only = vec![vec![0.0_f64; im * im]; 4];
    let mut saw_nontrivial_weight = false;
    for t_idx in 0..toks.len() {
        let step = probe_inkling2_step(&m_cpu, &toks[..=t_idx], &[t_idx], WspProbeTarget::Moe).unwrap();
        assert_eq!(step.accum.n_slots, 3);
        for il in [1usize, 2usize] {
            let slot = &step.accum.slots[il];
            assert_eq!(slot.phys_layer, 1);
            let rs = &slot.router_sparse[0];
            let sum_raw: f32 = rs.iter().map(|&(_, w)| w).sum::<f32>() + 1e-20_f32;
            let uncond = slot.moe_uncond_mean.as_ref().unwrap();
            for &(e_u16, w_raw) in rs {
                let e = e_u16 as usize;
                let w_eff_bf16 = reference::fp::bf16_to_f32(f32_to_bf16(w_raw / sum_raw));
                let w_eff = f64::from(w_eff_bf16);
                if (w_eff - 1.0).abs() > 1e-3 && w_eff > 0.0 {
                    saw_nontrivial_weight = true;
                }
                let m_e = &uncond[e];
                for i in 0..im {
                    let act_i = m_e[i] / w_eff;
                    for j in 0..=i {
                        let act_j = m_e[j] / w_eff;
                        let contrib = w_eff * (act_i * act_j);
                        ref_l1_both[e][i * im + j] += contrib;
                        if il == 1 {
                            ref_l1_slot1_only[e][i * im + j] += contrib;
                        }
                    }
                }
            }
        }
    }
    assert!(saw_nontrivial_weight, "top_k = 2 routing must exercise nontrivial weights != 1.0");

    let mut diff_from_single_visit = 0.0_f64;
    for e in 0..4 {
        let gc = rc.load_entry(1, "moe_down", Some(e), im).unwrap();
        let gg = rg.load_entry(1, "moe_down", Some(e), im).unwrap();
        assert_eq!(
            gc.raw_tiles().iter().flat_map(|t| t.iter().map(|v| v.to_bits())).collect::<Vec<_>>(),
            gg.raw_tiles().iter().flat_map(|t| t.iter().map(|v| v.to_bits())).collect::<Vec<_>>(),
            "Inkling2 k=2 layer 1 expert {e} GPU == CPU 0-ULP"
        );
        let tile = gc.tile(0, 0);
        for i in 0..im {
            for j in 0..=i {
                let got = tile[i * NB + j];
                let want = ref_l1_both[e][i * im + j];
                assert!(
                    (got - want).abs() <= 1e-12 * want.abs().max(1.0),
                    "Inkling2 layer 1 expert {e} ({i},{j}): got={got} want={want}"
                );
                diff_from_single_visit += (got - ref_l1_slot1_only[e][i * im + j]).abs();
            }
        }
    }
    assert!(diff_from_single_visit > 1e-6, "physical layer 1 Gram must accumulate BOTH virtual visits (il=1 & il=2)");
}

#[test]
fn mixed_singular_and_plural_shared_experts_per_layer_serialization_and_reload_0ulp() {
    let _g = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let work = TmpPath::dir("wsp-mixed-sh", "work");
    let mixed_dir = work.join("mixed");
    let (nl, d, f_exp, f_sh, num_e, top_k, v, h, hkv) = (2usize, 16, 12, 8, 4, 2, 32, 2, 1);
    let hd = d / h;
    let cfg = format!(
        r#"{{"model_type":"qwen3_moe","hidden_size":{d},"num_hidden_layers":{nl},"num_attention_heads":{h},
        "num_key_value_heads":{hkv},"head_dim":{hd},"intermediate_size":{f_exp},"moe_intermediate_size":{f_exp},
        "shared_expert_intermediate_size":{f_sh},"num_experts":{num_e},"num_experts_per_tok":{top_k},
        "decoder_sparse_step":1,"norm_topk_prob":true,"vocab_size":{v},"rms_norm_eps":1e-06,
        "rope_theta":1000000.0,"tie_word_embeddings":true}}"#
    );
    std::fs::create_dir_all(&mixed_dir).unwrap();
    std::fs::write(mixed_dir.join("config.json"), cfg).unwrap();
    write_tiny_tokenizer(&mixed_dir, v);
    let mut s = 0x7777u64;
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
        // Layer 0: singular `shared_expert`; Layer 1: plural `shared_experts`.
        let stem = if l == 0 { "shared_expert" } else { "shared_experts" };
        add(format!("{lp}.mlp.{stem}.gate_proj.weight"), &[f_sh, d], 0.25, 0.0);
        add(format!("{lp}.mlp.{stem}.up_proj.weight"), &[f_sh, d], 0.25, 0.0);
        add(format!("{lp}.mlp.{stem}.down_proj.weight"), &[d, f_sh], 0.25, 0.0);
        add(format!("{lp}.mlp.shared_expert_gate.weight"), &[1, d], 0.25, 0.0);
        add(format!("{lp}.input_layernorm.weight"), &[d], 0.1, 1.0);
        add(format!("{lp}.post_attention_layernorm.weight"), &[d], 0.1, 1.0);
    }
    add("model.norm.weight".into(), &[d], 0.1, 1.0);
    let refs: Vec<(&str, &Array)> = arrs.iter().map(|(n, a)| (n.as_str(), a)).collect();
    safetensors::save(mixed_dir.join("model.safetensors"), &refs, &[("format", "pt")]).unwrap();

    let toks = [1u32, 3, 5, 7, 11];
    let mut mg = LlamaModel::load(&mixed_dir, Device::Gpu).unwrap();
    let mut mc = LlamaModel::load(&mixed_dir, Device::Cpu).unwrap();
    detach_mapped_float_wsp_targets(&mut mg).unwrap();
    detach_mapped_float_wsp_targets(&mut mc).unwrap();

    let mut sg = WeightEditSession::new(&mg).unwrap();
    let mut sc = WeightEditSession::new(&mc).unwrap();
    sg.snapshot();
    sc.snapshot();
    let dir_f32 = prng_vals(d, 4242, 0.5, 0.0);
    for l in 0..2 {
        let op = EditOp::ProjectColumns {
            layer: l,
            target: ColumnTarget::SharedExpert,
            cols: vec![0, 3],
            dir_f32: dir_f32.clone(),
            alpha: 0.5,
            norm_preserving: true,
        };
        sg.apply(&mut mg, &op).unwrap();
        sc.apply(&mut mc, &op).unwrap();
    }
    assert!(sg.commit());
    let ed_g = mg.logits_from_hidden(&mg.hidden_states(&toks).unwrap()).unwrap().to_bits().unwrap();
    let ed_c = mc.logits_from_hidden(&mc.hidden_states(&toks).unwrap()).unwrap().to_bits().unwrap();
    assert_eq!(ed_g, ed_c, "mixed singular+plural edit GPU == CPU 0-ULP");

    let l0_sing = "model.layers.0.mlp.shared_expert.down_proj.weight";
    let l0_plur = "model.layers.0.mlp.shared_experts.down_proj.weight";
    let l1_sing = "model.layers.1.mlp.shared_expert.down_proj.weight";
    let l1_plur = "model.layers.1.mlp.shared_experts.down_proj.weight";

    let edits_txt = sg.edits_json();
    assert!(edits_txt.contains(l0_sing) && !edits_txt.contains(l0_plur), "edits.json L0 must be singular");
    assert!(edits_txt.contains(l1_plur) && !edits_txt.contains(l1_sing), "edits.json L1 must be plural");

    let sess_path = work.join("mixed_session.json");
    sg.save_state(&mg, &sess_path).unwrap();
    let sess_txt = std::fs::read_to_string(&sess_path).unwrap();
    assert!(sess_txt.contains(l0_sing) && !sess_txt.contains(l0_plur), "session.json L0 must be singular");
    assert!(sess_txt.contains(l1_plur) && !sess_txt.contains(l1_sing), "session.json L1 must be plural");

    let patches = collect_patched_tensors(&mg, &mixed_dir, &sg).unwrap();
    let names: Vec<&str> = patches.iter().map(|p| p.name.as_str()).collect();
    assert_eq!(names, vec![l0_sing, l1_plur]);
    let out_dir = work.join("mixed_patched");
    save_patched_safetensors(&mixed_dir, &out_dir, &patches, &PatchOpts::default()).unwrap();
    let m_reloaded = LlamaModel::load(&out_dir, Device::Gpu).unwrap();
    assert_eq!(
        m_reloaded.logits_from_hidden(&m_reloaded.hidden_states(&toks).unwrap()).unwrap().to_bits().unwrap(),
        ed_g,
        "mixed patched safetensors reload 0-ULP"
    );

    let mut m_rep = LlamaModel::load(&mixed_dir, Device::Cpu).unwrap();
    let _ = replay_edits_json(&mut m_rep, Some(&mixed_dir), &edits_txt).unwrap();
    assert_eq!(
        m_rep.logits_from_hidden(&m_rep.hidden_states(&toks).unwrap()).unwrap().to_bits().unwrap(),
        ed_c
    );
    let mut m_st = LlamaModel::load(&mixed_dir, Device::Cpu).unwrap();
    let _ = WeightEditSession::load_state(&mut m_st, &sess_path).unwrap();
    assert_eq!(
        m_st.logits_from_hidden(&m_st.hidden_states(&toks).unwrap()).unwrap().to_bits().unwrap(),
        ed_c
    );
}
