#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Python `ctypes` ABI integration test for `LlamaModel.inkling2_loop_depth_nlls`
//! (`rx_inkling2_loop_depth_nlls`): verifies 0-ULP IEEE-754 bit parity against Rust
//! `rustymetal::nn::inkling2_loop_depth_nlls` across `mask=None`, bool masks, 0/1 masks,
//! `num_passes > 16` auto-grow retry, and fail-closed `RustyMetalError` status codes.

use crate::common::find_or_build_cdylib;
use crate::tmp_path::TmpPath;
use crate::wsp::write_synth_dense;
use rustymetal::nn::{LlamaModel, inkling2_loop_depth_nlls};
use rustymetal::{Array, Device, Dtype, safetensors};
use std::path::{Path, PathBuf};
use std::process::Command;

const TOKENS: [u32; 6] = [3, 7, 11, 5, 19, 2];
const PARTIAL_MASK: [bool; 5] = [false, true, false, true, true];

fn write_synth_inkling2_loop(dir: &Path, num_passes: usize) {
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
      "num_passes": {num_passes},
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

fn bits_csv(vals: &[f32]) -> String {
    vals.iter()
        .map(|v| v.to_bits().to_string())
        .collect::<Vec<_>>()
        .join(",")
}

#[test]
fn python_inkling2_loop_depth_nlls_0ulp_parity_and_refusals() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let dylib = find_or_build_cdylib(&manifest_dir);
    let work = TmpPath::dir("rustymetal-capi-depth-probe", "work");
    let ink2_dir = work.join("inkling2_k3");
    let ink2_deep_dir = work.join("inkling2_k18");
    let dense_dir = work.join("dense");
    write_synth_inkling2_loop(&ink2_dir, 3);
    write_synth_inkling2_loop(&ink2_deep_dir, 18);
    write_synth_dense(&dense_dir);

    let all_mask = [true; TOKENS.len() - 1];
    let m_gpu = LlamaModel::load(&ink2_dir, Device::Gpu).unwrap();
    let m_cpu = LlamaModel::load(&ink2_dir, Device::Cpu).unwrap();
    let all_gpu = inkling2_loop_depth_nlls(&m_gpu, &TOKENS, &all_mask).unwrap();
    let all_cpu = inkling2_loop_depth_nlls(&m_cpu, &TOKENS, &all_mask).unwrap();
    let part_gpu = inkling2_loop_depth_nlls(&m_gpu, &TOKENS, &PARTIAL_MASK).unwrap();
    let part_cpu = inkling2_loop_depth_nlls(&m_cpu, &TOKENS, &PARTIAL_MASK).unwrap();
    assert_eq!(all_gpu.len(), 3);
    assert_eq!(bits_csv(&all_gpu), bits_csv(&all_cpu));
    assert_eq!(bits_csv(&part_gpu), bits_csv(&part_cpu));
    assert_ne!(all_gpu[0].to_bits(), all_gpu[2].to_bits());
    assert_ne!(bits_csv(&all_gpu), bits_csv(&part_gpu));

    let m_deep = LlamaModel::load(&ink2_deep_dir, Device::Gpu).unwrap();
    let deep_gpu = inkling2_loop_depth_nlls(&m_deep, &TOKENS, &all_mask).unwrap();
    assert_eq!(deep_gpu.len(), 18);

    let py_run = Command::new("python3")
        .arg("-B")
        .arg(manifest_dir.join("tests/py/depth_probe.py"))
        .arg(&ink2_dir)
        .arg(&ink2_deep_dir)
        .arg(&dense_dir)
        .arg(bits_csv(&all_gpu))
        .arg(bits_csv(&part_gpu))
        .arg(bits_csv(&deep_gpu))
        .env("PYTHONPATH", manifest_dir.join("python"))
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .env("RUSTYMETAL_CAPI_LIB", &dylib)
        .output()
        .unwrap();
    drop(work);
    assert!(
        py_run.status.success(),
        "Python depth_probe failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&py_run.stdout),
        String::from_utf8_lossy(&py_run.stderr)
    );
}
