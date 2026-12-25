#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Comprehensive unit and integration tests for `wsp-alphaedit-nullspace` (Slice 2 + Path 1 Addendum):
//! - `cov_build`: Dense strip-height 0-ULP invariance, MoE T0 + `sigmoid_pre_input` guard + zero-fire,
//!   `.cov` `RMXWCOV\0` v1 round-trip / corruption / key-mismatch / non-finite abort.
//! - `solver_and_ops`: Column-sparse `(K₀ K₀ᵀ)_{C,C}` proof (`j ∉ C` 0-ULP, `weights_edited_pct`,
//!   `saved_cols` RAM), `--dense-nullspace` `RawSliceBits` + 8 GiB cap + offset overflow, Regime-1 &
//!   Regime-2 Woodbury 0-ULP vs scalar normal equations, multi-thread Cholesky, single-`R_dt`
//!   `AddLowRank` / `AddExpertLowRank`, `edits.json` v3 replay + v2 refusal + LIFO rollback +
//!   multi-round `committed_keys` `session.json` persistence.
//! - `path1_addendum`: Span-only specificity (`ε = 0x1p-20`), `probe-depth` last-layer 0-ULP vs
//!   Exact `forward` + `IGD` gag-order detection, `implant` gate-weighted `δ_e` + shared session
//!   interop, Copy-on-Read `PleTable` overlay + `PleRowCache2Q::invalidate` + 0-ULP rollback +
//!   unchanged `--ple` SHA-256 + `Q8_0` fractional refusal, and end-to-end CLI tests.

#[path = "../support/gemma4_safetensors.rs"]
pub(crate) mod gemma4_safetensors;
#[path = "../support/tiny_qwen4.rs"]
pub mod tiny_qwen4;
#[path = "../support/tmp_path.rs"]
pub(crate) mod tmp_path;

pub(crate) static TELEMETRY_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

mod cov_build;
mod fix_packet_regressions;
mod path1_addendum;
mod solver_and_ops;

use rustymetal::moe::Experts;
use rustymetal::nn::{FeedForward, Linear, LlamaModel};
use rustymetal::{Array, Device, Dtype, safetensors};
use std::path::Path;

pub fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_rustymetal")
}

/// Strip the `Error::Display` variant prefix while asserting the exact `Error` message payload.
pub fn err_msg(e: rustymetal::Error) -> String {
    match e {
        rustymetal::Error::InvalidArgument(s)
        | rustymetal::Error::Unsupported(s)
        | rustymetal::Error::Format(s)
        | rustymetal::Error::Internal(s) => s,
        other => other.to_string(),
    }
}

pub fn write_tiny_tokenizer(dir: &Path, vocab: usize) {
    let mut vocab_entries = Vec::with_capacity(vocab);
    for i in 0..vocab {
        let tok = if i == 0 {
            "<|endoftext|>".to_string()
        } else if i <= 26 {
            ((b'a' + (i as u8 - 1)) as char).to_string()
        } else {
            format!("t{i}")
        };
        vocab_entries.push(format!("\"{tok}\":{i}"));
    }
    let tok_json = format!(
        r#"{{"version":"1.0","model":{{"type":"BPE","vocab":{{{}}},"merges":[]}},"pre_tokenizer":{{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}},"decoder":{{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}},"added_tokens":[]}}"#,
        vocab_entries.join(",")
    );
    std::fs::write(dir.join("tokenizer.json"), tok_json).unwrap();
}

pub fn write_dense_bf16(dir: &Path, num_layers: usize, d: usize, f: usize, seed: u64) {
    let (v, h, hkv) = (32usize, 2usize, 1usize);
    let hd = d / h;
    let cfg = format!(
        r#"{{"model_type":"qwen3","hidden_size":{d},"num_hidden_layers":{num_layers},"num_attention_heads":{h},
        "num_key_value_heads":{hkv},"head_dim":{hd},"intermediate_size":{f},"vocab_size":{v},
        "rms_norm_eps":1e-06,"rope_theta":1000000.0,"tie_word_embeddings":true}}"#
    );
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join("config.json"), cfg).unwrap();
    write_tiny_tokenizer(dir, v);
    let mut s = seed;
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
        arrs.push((name, Array::from_slice(&vals, shape, Device::Cpu).unwrap().astype(Dtype::BF16)));
    };
    add("model.embed_tokens.weight".into(), &[v, d], 0.35, 0.0);
    for l in 0..num_layers {
        let lp = format!("model.layers.{l}");
        add(format!("{lp}.self_attn.q_proj.weight"), &[h * hd, d], 0.25, 0.0);
        add(format!("{lp}.self_attn.k_proj.weight"), &[hkv * hd, d], 0.25, 0.0);
        add(format!("{lp}.self_attn.v_proj.weight"), &[hkv * hd, d], 0.25, 0.0);
        add(format!("{lp}.self_attn.o_proj.weight"), &[d, h * hd], 0.25, 0.0);
        add(format!("{lp}.self_attn.q_norm.weight"), &[hd], 0.1, 1.0);
        add(format!("{lp}.self_attn.k_norm.weight"), &[hd], 0.1, 1.0);
        add(format!("{lp}.mlp.gate_proj.weight"), &[f, d], 0.25, 0.0);
        add(format!("{lp}.mlp.up_proj.weight"), &[f, d], 0.25, 0.0);
        add(format!("{lp}.mlp.down_proj.weight"), &[d, f], 0.25, 0.0);
        add(format!("{lp}.input_layernorm.weight"), &[d], 0.1, 1.0);
        add(format!("{lp}.post_attention_layernorm.weight"), &[d], 0.1, 1.0);
    }
    add("model.norm.weight".into(), &[d], 0.1, 1.0);
    let refs: Vec<(&str, &Array)> = arrs.iter().map(|(n, a)| (n.as_str(), a)).collect();
    safetensors::save(dir.join("model.safetensors"), &refs, &[("format", "pt")]).unwrap();
}

pub fn write_moe_bf16(dir: &Path, num_layers: usize, d: usize, f_exp: usize, num_e: usize, top_k: usize, seed: u64) {
    let (v, h, hkv) = (32usize, 2usize, 1usize);
    let hd = d / h;
    let cfg = format!(
        r#"{{"model_type":"qwen3_moe","hidden_size":{d},"num_hidden_layers":{num_layers},"num_attention_heads":{h},
        "num_key_value_heads":{hkv},"head_dim":{hd},"intermediate_size":{f_exp},"moe_intermediate_size":{f_exp},
        "num_experts":{num_e},"num_experts_per_tok":{top_k},"decoder_sparse_step":1,"norm_topk_prob":true,
        "vocab_size":{v},"rms_norm_eps":1e-06,"rope_theta":1000000.0,"tie_word_embeddings":true}}"#
    );
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join("config.json"), cfg).unwrap();
    write_tiny_tokenizer(dir, v);
    let mut s = seed;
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
        arrs.push((name, Array::from_slice(&vals, shape, Device::Cpu).unwrap().astype(Dtype::BF16)));
    };
    add("model.embed_tokens.weight".into(), &[v, d], 0.35, 0.0);
    for l in 0..num_layers {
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
        add(format!("{lp}.input_layernorm.weight"), &[d], 0.1, 1.0);
        add(format!("{lp}.post_attention_layernorm.weight"), &[d], 0.1, 1.0);
    }
    add("model.norm.weight".into(), &[d], 0.1, 1.0);
    let refs: Vec<(&str, &Array)> = arrs.iter().map(|(n, a)| (n.as_str(), a)).collect();
    safetensors::save(dir.join("model.safetensors"), &refs, &[("format", "pt")]).unwrap();
}

pub fn dense_down_bits(m: &LlamaModel, layer: usize) -> Vec<u32> {
    match &m.layers[layer].mlp {
        FeedForward::Dense(mlp) => match &mlp.down {
            Linear::Dense { w, .. } => w.to_bits().unwrap(),
            _ => unreachable!(),
        },
        _ => unreachable!(),
    }
}

pub fn moe_down_bits(m: &LlamaModel, layer: usize) -> Vec<u32> {
    match &m.layers[layer].mlp {
        FeedForward::Moe(moe) => match &moe.down {
            Experts::Dense { w } => w.to_bits().unwrap(),
            _ => unreachable!(),
        },
        _ => unreachable!(),
    }
}

mod abliterate;
mod arch_hygiene_gemma4_ple;
mod arch_hygiene_round1_fixes;
mod chain_rule;
mod edit_cli;
mod edits_replay;
mod glm_projection_export;
mod harness;
mod hybrid_gdn_readout;
mod hybrid_gdn_round1_fixes;
mod loop_detect;
mod mla_and_kda_boundaries;
mod mla_and_kda_fixtures;
mod mla_and_kda_round1_fixes;
mod mla_and_kda_spine;
mod nh_lfm2_boundaries;
mod nh_mamba2_lfm2;
mod nh_mamba2_lfm2_fixtures;
mod safety_guards;
mod session_persist;
mod session_persist_regressions;
mod verify_quant_imatrix;
mod w0_cumulative_guards;
