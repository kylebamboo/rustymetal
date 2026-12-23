#![allow(clippy::unwrap_used, clippy::expect_used)]
//! End-to-end C11 (`-Wall -Wextra -Werror`) and Python `ctypes` ABI tests for WSP
//! (`rx_wsp_session_handle`, `rx_wsp_seed_protected_direction`, `rx_wsp_scale_expert_scalar`,
//! `WeightEditSession`), plus symbol-table check asserting ZERO gradient / backward / VJP /
//! optimizer exports in `librustymetal_capi`.

mod common;
#[path = "../../rustymetal/tests/support/gemma4_safetensors.rs"]
mod g4st;
#[path = "../../rustymetal/tests/support/tmp_path.rs"]
mod tmp_path;

use common::{compile_c, find_or_build_cdylib};
use rustymetal::{Array, Device, Dtype, safetensors};
use std::path::{Path, PathBuf};
use std::process::Command;
use tmp_path::TmpPath;

fn write_synth_dense(dir: &Path) {
    let (v, d, h, hkv, hd, f) = (16usize, 16usize, 2usize, 1usize, 8usize, 24usize);
    let cfg = format!(
        r#"{{"model_type":"qwen3","hidden_size":{d},"num_hidden_layers":1,"num_attention_heads":{h},
        "num_key_value_heads":{hkv},"head_dim":{hd},"intermediate_size":{f},"vocab_size":{v},
        "rms_norm_eps":1e-06,"rope_theta":1000000.0,"tie_word_embeddings":true}}"#
    );
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join("config.json"), cfg).unwrap();
    let mut s = 0x5753_5043_4150_4901u64;
    let mut arrs: Vec<(String, Array)> = Vec::new();
    let mut add = |name: String, shape: &[usize], scale: f32, center: f32| {
        let n: usize = shape.iter().product();
        let vals: Vec<f32> = (0..n)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u = ((s >> 40) as f32) / ((1u64 << 24) as f32);
                center + (2.0 * u - 1.0) * scale
            })
            .collect();
        arrs.push((name, Array::from_slice(&vals, shape, Device::Cpu).unwrap()));
    };
    add("model.embed_tokens.weight".into(), &[v, d], 0.35, 0.0);
    add("model.layers.0.self_attn.q_proj.weight".into(), &[h * hd, d], 0.25, 0.0);
    add("model.layers.0.self_attn.k_proj.weight".into(), &[hkv * hd, d], 0.25, 0.0);
    add("model.layers.0.self_attn.v_proj.weight".into(), &[hkv * hd, d], 0.25, 0.0);
    add("model.layers.0.self_attn.o_proj.weight".into(), &[d, h * hd], 0.25, 0.0);
    add("model.layers.0.self_attn.q_norm.weight".into(), &[hd], 0.1, 1.0);
    add("model.layers.0.self_attn.k_norm.weight".into(), &[hd], 0.1, 1.0);
    add("model.layers.0.mlp.gate_proj.weight".into(), &[f, d], 0.25, 0.0);
    add("model.layers.0.mlp.up_proj.weight".into(), &[f, d], 0.25, 0.0);
    add("model.layers.0.mlp.down_proj.weight".into(), &[d, f], 0.25, 0.0);
    add("model.layers.0.input_layernorm.weight".into(), &[d], 0.1, 1.0);
    add("model.layers.0.post_attention_layernorm.weight".into(), &[d], 0.1, 1.0);
    add("model.norm.weight".into(), &[d], 0.1, 1.0);
    let refs: Vec<(&str, &Array)> = arrs.iter().map(|(n, a)| (n.as_str(), a)).collect();
    safetensors::save(dir.join("model.safetensors"), &refs, &[("format", "pt")]).unwrap();
}

/// Write a 2-layer synthetic BF16 Gemma 4 checkpoint where layer 0 `router.per_expert_scale` holds
/// F32 special values (`-0.0` + subnormal `0x0000_0001` + normal values) and layer 1
/// `router.per_expert_scale` is stored on disk as `BF16` (exercising eager `eval` on fresh load).
fn write_synth_gemma4_bf16(dir: &Path) {
    let mut ts = g4st::tensors();
    let l0_scale = format!("{}layers.0.router.per_expert_scale", g4st::PREFIX);
    let l1_scale = format!("{}layers.1.router.per_expert_scale", g4st::PREFIX);
    let special_l0: [f32; 4] = [
        1.35_f32,
        f32::from_bits(0x0000_0001),
        -0.85_f32,
        f32::from_bits((-0.0_f32).to_bits()),
    ];
    for (name, arr) in &mut ts {
        if name == &l0_scale {
            *arr = Array::from_slice(&special_l0, &[4], Device::Cpu).unwrap();
        } else if name == &l1_scale {
            *arr = arr.try_astype(Dtype::BF16).unwrap();
        }
    }
    g4st::write_single(dir, &g4st::config_json(), &ts);
}

fn write_synth_inkling2_bf16(dir: &Path) {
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
    "loop_config": {{
      "core_start": 1,
      "core_end": 2,
      "num_passes": 2,
      "gate_rank": {gate_rank},
      "is_varloop": false
    }}
  }}
}}"#
    );
    std::fs::write(dir.join("config.json"), cfg).unwrap();

    let mut ts: Vec<(String, Array)> = Vec::new();
    let mut add = |name: String, shape: &[usize], seed: u32, bf16: bool| {
        let n: usize = shape.iter().product();
        let vals: Vec<f32> = (0..n)
            .map(|i| {
                let x = ((i as u32).wrapping_mul(2654435761) ^ seed) as f32 / (u32::MAX as f32) - 0.5;
                x * 0.2
            })
            .collect();
        let a = Array::from_slice(&vals, shape, Device::Cpu).unwrap();
        ts.push((name, if bf16 { a.astype(Dtype::BF16) } else { a }));
    };

    let p = "model.llm.";
    add(format!("{p}embed.weight"), &[vocab, d], 1, true);
    add(format!("{p}embed_norm.weight"), &[d], 2, false);
    add(format!("{p}norm.weight"), &[d], 3, false);
    add(format!("{p}attn_res.output_query"), &[1, d], 4, false);
    add(format!("{p}unembed.weight"), &[vocab, d], 5, true);
    for i in 0..2usize {
        let lp = format!("{p}layers.{i}");
        let is_swa = i == 0;
        let e_layer = if is_swa { swa_w } else { rel_ext };
        let seed = (i as u32 + 1) * 100;
        add(format!("{lp}.attn.wq_du.weight"), &[q_dim, d], seed + 1, true);
        add(format!("{lp}.attn.wk_dv.weight"), &[kv_dim, d], seed + 2, true);
        add(format!("{lp}.attn.wv_dv.weight"), &[kv_dim, d], seed + 3, true);
        add(format!("{lp}.attn.wo_ud.weight"), &[d, q_dim], seed + 4, true);
        add(format!("{lp}.attn.gate_attn.weight"), &[q_dim, d], seed + 5, true);
        add(format!("{lp}.attn.wr_du.weight"), &[rel_dim, d], seed + 6, true);
        add(format!("{lp}.attn.attn_sink_proj.weight"), &[h, d], seed + 7, true);
        add(format!("{lp}.attn.q_l2_clip.scale"), &[h, hd], seed + 8, false);
        add(format!("{lp}.attn.rel_l2_clip.scale"), &[h, d_rel], seed + 9, false);
        add(format!("{lp}.attn.rel_logits_proj.proj"), &[d_rel, e_layer], seed + 10, false);
        if is_swa {
            add(format!("{lp}.attn_norm.weight"), &[d], seed + 11, false);
            add(format!("{lp}.attn.k_sconv.weight"), &[kv_dim, k_conv], seed + 12, false);
            add(format!("{lp}.attn.v_sconv.weight"), &[kv_dim, k_conv], seed + 13, false);
        } else {
            add(format!("{lp}.q_input_norm.weight"), &[d], seed + 11, false);
            add(format!("{lp}.k_input_norm.weight"), &[d], seed + 12, false);
            add(format!("{lp}.v_input_norm.weight"), &[d], seed + 13, false);
            add(format!("{lp}.attn.k_sconv.weight_proj"), &[k_conv * hkv, d], seed + 14, true);
            add(format!("{lp}.attn.v_sconv.weight_proj"), &[k_conv * hkv, d], seed + 15, true);
            add(format!("{lp}.attn.k_sconv.static_w"), &[k_conv, kv_dim], seed + 16, false);
            add(format!("{lp}.attn.v_sconv.static_w"), &[k_conv, kv_dim], seed + 17, false);
        }
        add(format!("{lp}.attn_sconv.weight"), &[d, k_conv], seed + 18, false);
        add(format!("{lp}.mlp_sconv.weight"), &[d, k_conv], seed + 19, false);
        if i > 0 {
            add(format!("{p}attn_res.attn_queries.{}", i - 1), &[3, d], seed + 20, false);
        }
        add(format!("{p}attn_res.mlp_queries.{i}"), &[1, d], seed + 21, false);
        add(format!("{lp}.mlp_norm.weight"), &[d], seed + 22, false);
        add(format!("{lp}.mlp.gate.weight"), &[e, d], seed + 23, true);
        add(format!("{lp}.mlp.experts.w13_weight"), &[e, 2 * im, d], seed + 24, true);
        add(format!("{lp}.mlp.experts.w2_weight"), &[e, d, im], seed + 25, true);
    }
    add(format!("{p}middle_cycle_cross_pass_queries"), &[2, d], 900, false);
    add(format!("{p}middle_cycle_cross_pass_kv_queries"), &[2, d], 901, false);
    for (ci, name) in ["attn", "k", "v", "mlp"].iter().enumerate() {
        let base = 910 + (ci as u32) * 10;
        let cp = format!("{p}layers.1.controllers.{name}");
        add(format!("{cp}.down_weight"), &[gate_rank, 2 * d], base, true);
        add(format!("{cp}.gain_weight"), &[d, gate_rank], base + 1, true);
        add(format!("{cp}.forget_weight"), &[d, gate_rank], base + 2, true);
    }
    let refs: Vec<(&str, &Array)> = ts.iter().map(|(n, a)| (n.as_str(), a)).collect();
    safetensors::save(dir.join("model.safetensors"), &refs, &[("format", "pt")]).unwrap();
}

#[test]
fn c11_and_python_wsp_session_abi_and_zero_grad_exports() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let dylib = find_or_build_cdylib(&manifest_dir);
    let dylib_dir = dylib.parent().unwrap();
    let work = TmpPath::dir("rustymetal-capi-wsp-abi", "work");
    let model_dir = work.join("model");
    let g4_dir = work.join("gemma4");
    let ink2_dir = work.join("inkling2");
    write_synth_dense(&model_dir);
    write_synth_gemma4_bf16(&g4_dir);
    write_synth_inkling2_bf16(&ink2_dir);

    // 1. Verify zero exported gradient / backward / VJP / optimizer symbols in the cdylib.
    let nm = Command::new("nm").args(["-gU"]).arg(&dylib).output().unwrap();
    assert!(nm.status.success(), "nm -gU failed");
    let syms = String::from_utf8_lossy(&nm.stdout);
    let mut saw_seed = false;
    let mut saw_scale_scalar = false;
    let mut saw_save_state = false;
    let mut saw_load_state = false;
    for line in syms.lines() {
        if let Some(sym) = line.split_whitespace().last() {
            let trimmed = sym.trim_start_matches('_');
            if trimmed == "rx_wsp_seed_protected_direction" {
                saw_seed = true;
            } else if trimmed == "rx_wsp_scale_expert_scalar" {
                saw_scale_scalar = true;
            } else if trimmed == "rx_wsp_session_save_state" {
                saw_save_state = true;
            } else if trimmed == "rx_wsp_session_load_state" {
                saw_load_state = true;
            }
            if trimmed.starts_with("rx_") {
                for banned in ["grad", "backward", "vjp", "optim", "adam"] {
                    assert!(
                        !trimmed.contains(banned),
                        "forbidden gradient/optimizer symbol exported from capi: {trimmed}"
                    );
                }
            }
        }
    }
    assert!(saw_seed, "missing exported symbol rx_wsp_seed_protected_direction");
    assert!(saw_scale_scalar, "missing exported symbol rx_wsp_scale_expert_scalar");
    assert!(saw_save_state, "missing exported symbol rx_wsp_session_save_state");
    assert!(saw_load_state, "missing exported symbol rx_wsp_session_load_state");

    // 2. Compile and run strict C11 (-Wall -Wextra -Werror) consumer on Dense + BF16 Gemma 4.
    let state_dir = work.join("state");
    std::fs::create_dir_all(&state_dir).unwrap();
    let c_src = manifest_dir.join("tests/c/wsp_session.c");
    let c_bin = compile_c(&manifest_dir, dylib_dir, &c_src, &work.join("wsp_session"));
    let c_run = Command::new(&c_bin)
        .arg(&model_dir)
        .arg(&g4_dir)
        .arg(&state_dir)
        .output()
        .unwrap();
    assert!(
        c_run.status.success(),
        "C11 wsp_session failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&c_run.stdout),
        String::from_utf8_lossy(&c_run.stderr)
    );

    // 3. Run Python ctypes consumer on Dense + BF16 Gemma 4 + BF16 Inkling 2.
    let py_run = Command::new("python3")
        .arg("-B")
        .arg(manifest_dir.join("tests/py/wsp_session.py"))
        .arg(&model_dir)
        .arg(&g4_dir)
        .arg(&state_dir)
        .arg(&ink2_dir)
        .env("PYTHONPATH", manifest_dir.join("python"))
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .env("RUSTYMETAL_CAPI_LIB", &dylib)
        .output()
        .unwrap();
    assert!(
        py_run.status.success(),
        "Python wsp_session failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&py_run.stdout),
        String::from_utf8_lossy(&py_run.stderr)
    );
}
