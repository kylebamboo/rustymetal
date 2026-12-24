#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Integration & specification proof tests for `inkling2-hf-mixed-loader`:
//! - Mixed NVFP4 (`0..=1`) + MXFP8 (`2..=3`, `[E,N,K/32]` & `[E,N/32,K/32]` + DAZ-safe `e<2`)
//!   HF `inkling2_loop` loader with `0-ULP` (`to_bits()`) GPU == CPU parity
//! - Streaming `hf-to-gguf --outtype bf16 --text-only` export + GGUF reload parity
//! - All 8 pinned verbatim error strings (#25–#32 in `approved-spec.md` §2.3)
//! - `GgufWeight::from_nvfp4_planes` and `gguf/scale.rs` non-finite/<=0 NVFP4 scale validation

use reference::fp::{f8_e4m3_to_f32, f32_to_bf16};
use reference::gguf::{KVALUES_MXFP4, nvfp4_value};
use rustymetal::gguf::{GgmlType, Gguf};
use rustymetal::gguf_write::PleExportMode;
use rustymetal::hf_to_gguf::{ConvertOptions, convert_hf_dir};
use rustymetal::json::Json;
use rustymetal::moe::Experts;
use rustymetal::nn::{Linear, LlamaModel, Weights};
use rustymetal::{Array, Device, Dtype, Error, ExecMode, GgufFormat, GgufWeight};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

/// Serializes tests that open mapped weight files so global `alloc::mapped_bytes()` assertions
/// never observe transient mapped windows held by a sibling test thread.
static MAPPED_LOCK: Mutex<()> = Mutex::new(());

fn make_tmp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "rmx-ink2-hf-{tag}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

struct RawTensor {
    name: String,
    dtype: &'static str,
    shape: Vec<usize>,
    bytes: Vec<u8>,
}

fn write_raw_safetensors(path: &Path, tensors: &[RawTensor]) {
    let mut header = Vec::new();
    let mut data = Vec::new();
    for t in tensors {
        let begin = data.len();
        data.extend_from_slice(&t.bytes);
        let end = data.len();
        header.push((
            t.name.clone(),
            Json::Object(vec![
                ("dtype".into(), Json::String(t.dtype.into())),
                ("shape".into(), Json::Array(t.shape.iter().map(|&d| Json::from_u64(d as u64)).collect())),
                ("data_offsets".into(), Json::Array(vec![Json::from_u64(begin as u64), Json::from_u64(end as u64)])),
            ]),
        ));
    }
    let mut h = Json::Object(header).to_json().into_bytes();
    h.resize(h.len().div_ceil(8) * 8, b' ');
    let mut out = Vec::with_capacity(8 + h.len() + data.len());
    out.extend_from_slice(&(h.len() as u64).to_le_bytes());
    out.extend_from_slice(&h);
    out.extend_from_slice(&data);
    std::fs::write(path, out).unwrap();
}

fn bf16_vec(n: usize, seed: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity(n * 2);
    for i in 0..n {
        let x = ((i as u32).wrapping_mul(2654435761) ^ seed) as f32 / (u32::MAX as f32) - 0.5;
        out.extend_from_slice(&f32_to_bf16(x * 0.25).to_le_bytes());
    }
    out
}

fn f32_vec(n: usize, seed: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity(n * 4);
    for i in 0..n {
        let x = ((i as u32).wrapping_mul(2246822519) ^ seed) as f32 / (u32::MAX as f32) - 0.5;
        out.extend_from_slice(&(x * 0.2).to_le_bytes());
    }
    out
}

fn bf16_tensor(name: impl Into<String>, shape: Vec<usize>, seed: u32) -> RawTensor {
    let n: usize = shape.iter().product();
    RawTensor { name: name.into(), dtype: "BF16", shape, bytes: bf16_vec(n, seed) }
}

fn f32_tensor(name: impl Into<String>, shape: Vec<usize>, seed: u32) -> RawTensor {
    let n: usize = shape.iter().product();
    RawTensor { name: name.into(), dtype: "F32", shape, bytes: f32_vec(n, seed) }
}

struct Fixture {
    dir: PathBuf,
    // Keep NVFP4 layer 0 w13 raw planes & MXFP8 layer 2/3 raw planes for 0-ULP reference checks
    nvfp4_w13: Vec<u8>,
    nvfp4_sc: Vec<u8>,
    nvfp4_amax: Vec<f32>,
    nvfp4_denom: f32,
    mxfp8_l2_w2: Vec<u8>,
    mxfp8_l2_sc: Vec<u8>,
    mxfp8_l3_w13: Vec<u8>,
    mxfp8_l3_sc: Vec<u8>,
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

/// Build a 4-layer looped Inkling 2 HF directory (`D=64, H=2, Hkv=1, Dh=32, E=4, im=64`):
/// layers 0 (SWA), 1 (Global) are NVFP4; layers 2 (SWA), 3 (Global) are MXFP8 (`[E,N,K/32]` & `[E,N/32,K/32]`).
fn build_mixed_fixture(tag: &str, with_visual: bool, with_mtp: bool) -> Fixture {
    let dir = make_tmp_dir(tag);
    let (d, h, hkv, hd, d_rel, rel_ext, swa_w, k_conv) = (64, 2, 1, 32, 4, 8, 8, 4);
    let (q_dim, kv_dim, rel_dim) = (h * hd, hkv * hd, h * d_rel);
    let (e, im, vocab, vocab_unpad, gate_rank) = (4, 64, 32, 28, 4);

    let cfg = format!(
        r#"{{
  "model_type": "inkling2_loop",
  "architectures": ["Inkling2LoopForConditionalGeneration"],
  "eos_token_id": 2,
  "text_config": {{
    "model_type": "inkling2_loop_text",
    "model_max_length": 1024,
    "hidden_size": {d},
    "num_hidden_layers": 4,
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
    "local_layer_ids": [0, 2],
    "sconv_kernel_size": {k_conv},
    "final_logit_softcapping": 30.0,
    "n_layers_per_attn_res_block": 2,
    "attn_res_normalize_values": true,
    "n_routed_experts": {e},
    "num_experts_per_tok": 2,
    "n_shared_experts": 0,
    "intermediate_size": {im},
    "mlp_gate_softcap": 4.0,
    "mlp_up_softcap": 25.0,
    "route_scale": 8.0,
    "loop_config": {{
      "core_start": 2,
      "core_end": 4,
      "num_passes": 2,
      "gate_rank": {gate_rank},
      "is_varloop": false
    }}
  }}
}}"#
    );
    std::fs::write(dir.join("config.json"), cfg).unwrap();

    let hqc = r#"{
  "quant_method": "inkling2",
  "model": {
    "parameter_groups": [
      {
        "compute_dtype": "nvfp4",
        "weight_block_shape": [1, 16],
        "weight_scale_format": "amax_denominator",
        "weight_transform": "nvfp4_nearest",
        "tensors": [
          "model.llm.layers.0.mlp.experts.w13_weight",
          "model.llm.layers.0.mlp.experts.w2_weight",
          "model.llm.layers.1.mlp.experts.w13_weight",
          "model.llm.layers.1.mlp.experts.w2_weight"
        ]
      },
      {
        "compute_dtype": "mxfp8",
        "weight_block_shape": [32, 32],
        "weight_transform": "mxfp8_nearest",
        "tensors": [
          "model.llm.layers.2.mlp.experts.w13_weight",
          "model.llm.layers.2.mlp.experts.w2_weight",
          "model.llm.layers.3.mlp.experts.w13_weight",
          "model.llm.layers.3.mlp.experts.w2_weight"
        ]
      }
    ]
  }
}"#;
    std::fs::write(dir.join("hf_quant_config.json"), hqc).unwrap();

    let mut ts = vec![
        bf16_tensor("model.llm.embed.weight", vec![vocab, d], 1),
        bf16_tensor("model.llm.embed_norm.weight", vec![d], 2),
        bf16_tensor("model.llm.norm.weight", vec![d], 3),
        bf16_tensor("model.llm.unembed.weight", vec![vocab, d], 4),
        f32_tensor("model.llm.attn_res.output_query", vec![d], 5),
        // core_len = 2 -> 2 * core_len = 4
        f32_tensor("model.llm.middle_cycle_cross_pass_queries", vec![4, d], 6),
        f32_tensor("model.llm.middle_cycle_cross_pass_kv_queries", vec![4, d], 7),
    ];

    let mut nvfp4_w13 = Vec::new();
    let mut nvfp4_sc = Vec::new();
    let nvfp4_amax = vec![0.12_f32, 0.18, 0.25, 0.31];
    let nvfp4_denom = 2688.0_f32;
    let mut mxfp8_l2_w2 = Vec::new();
    let mut mxfp8_l2_sc = Vec::new();
    let mut mxfp8_l3_w13 = Vec::new();
    let mut mxfp8_l3_sc = Vec::new();

    for i in 0..4usize {
        let lp = format!("model.llm.layers.{i}");
        let is_swa = i == 0 || i == 2;
        let e_layer = if is_swa { swa_w } else { rel_ext };
        let base_seed = (i as u32 + 1) * 100;

        ts.push(bf16_tensor(format!("{lp}.attn.wq_du.weight"), vec![q_dim, d], base_seed + 1));
        ts.push(bf16_tensor(format!("{lp}.attn.wk_dv.weight"), vec![kv_dim, d], base_seed + 2));
        ts.push(bf16_tensor(format!("{lp}.attn.wv_dv.weight"), vec![kv_dim, d], base_seed + 3));
        ts.push(bf16_tensor(format!("{lp}.attn.wo_ud.weight"), vec![d, q_dim], base_seed + 4));
        ts.push(bf16_tensor(format!("{lp}.attn.gate_attn.weight"), vec![q_dim, d], base_seed + 5));
        ts.push(bf16_tensor(format!("{lp}.attn.wr_du.weight"), vec![rel_dim, d], base_seed + 6));
        ts.push(bf16_tensor(format!("{lp}.attn.attn_sink_proj.weight"), vec![h, d], base_seed + 7));
        ts.push(bf16_tensor(format!("{lp}.attn.q_l2_clip.scale"), vec![h, hd], base_seed + 8));
        ts.push(bf16_tensor(format!("{lp}.attn.rel_l2_clip.scale"), vec![h, d_rel], base_seed + 9));
        ts.push(bf16_tensor(format!("{lp}.attn.rel_logits_proj.proj"), vec![d_rel, e_layer], base_seed + 10));
        ts.push(bf16_tensor(format!("{lp}.attn_sconv.weight"), vec![d, 1, k_conv], base_seed + 11));
        ts.push(bf16_tensor(format!("{lp}.mlp_sconv.weight"), vec![d, 1, k_conv], base_seed + 12));
        ts.push(bf16_tensor(format!("{lp}.mlp_norm.weight"), vec![d], base_seed + 13));
        ts.push(bf16_tensor(format!("{lp}.mlp.gate.weight"), vec![e, d], base_seed + 14));
        ts.push(f32_tensor(format!("{lp}.mlp.gate.bias"), vec![e], base_seed + 15));

        if is_swa {
            ts.push(bf16_tensor(format!("{lp}.attn_norm.weight"), vec![d], base_seed + 16));
            ts.push(bf16_tensor(format!("{lp}.attn.k_sconv.weight"), vec![kv_dim, 1, k_conv], base_seed + 17));
            ts.push(bf16_tensor(format!("{lp}.attn.v_sconv.weight"), vec![kv_dim, 1, k_conv], base_seed + 18));
        } else {
            ts.push(bf16_tensor(format!("{lp}.q_input_norm.weight"), vec![d], base_seed + 16));
            ts.push(bf16_tensor(format!("{lp}.k_input_norm.weight"), vec![d], base_seed + 17));
            ts.push(bf16_tensor(format!("{lp}.v_input_norm.weight"), vec![d], base_seed + 18));
            ts.push(bf16_tensor(format!("{lp}.attn.k_sconv.weight_proj"), vec![k_conv * hkv, d], base_seed + 19));
            ts.push(bf16_tensor(format!("{lp}.attn.v_sconv.weight_proj"), vec![k_conv * hkv, d], base_seed + 20));
            ts.push(bf16_tensor(format!("{lp}.attn.k_sconv.static_w"), vec![k_conv, kv_dim], base_seed + 21));
            ts.push(bf16_tensor(format!("{lp}.attn.v_sconv.static_w"), vec![k_conv, kv_dim], base_seed + 22));
        }

        if i > 0 {
            let q_shape = if is_swa { vec![d] } else { vec![3, d] };
            ts.push(f32_tensor(format!("model.llm.attn_res.attn_queries.{}", i - 1), q_shape, base_seed + 23));
        }
        ts.push(f32_tensor(format!("model.llm.attn_res.mlp_queries.{i}"), vec![d], base_seed + 24));

        if i >= 2 {
            for hnm in ["attn", "k", "v", "mlp"] {
                let cp = format!("{lp}.controllers.{hnm}");
                ts.push(bf16_tensor(format!("{cp}.down_weight"), vec![gate_rank, 2 * d], base_seed + 30));
                ts.push(bf16_tensor(format!("{cp}.gain_weight"), vec![d, gate_rank], base_seed + 31));
                ts.push(bf16_tensor(format!("{cp}.forget_weight"), vec![d, gate_rank], base_seed + 32));
            }
        }

        if i < 2 {
            // NVFP4 experts
            for (nm, n_rows, k_cols) in [("w13_weight", 2 * im, d), ("w2_weight", d, im)] {
                let w_bytes: Vec<u8> = (0..e * n_rows * (k_cols / 2))
                    .map(|idx| (((idx.wrapping_mul(17) + i * 3) & 0xf) | (((idx.wrapping_mul(31) + 5) & 0xf) << 4)) as u8)
                    .collect();
                let sc_bytes: Vec<u8> = (0..e * n_rows * (k_cols / 16))
                    .map(|idx| 0x58u8 + ((idx + i) % 0x20) as u8)
                    .collect();
                let amax_b: Vec<u8> = nvfp4_amax.iter().flat_map(|v| v.to_le_bytes()).collect();
                let denom_b = nvfp4_denom.to_le_bytes().to_vec();
                if i == 0 && nm == "w13_weight" {
                    nvfp4_w13 = w_bytes.clone();
                    nvfp4_sc = sc_bytes.clone();
                }
                ts.push(RawTensor { name: format!("{lp}.mlp.experts.{nm}"), dtype: "U8", shape: vec![e, n_rows, k_cols / 2], bytes: w_bytes });
                ts.push(RawTensor { name: format!("{lp}.mlp.experts.{nm}_scale"), dtype: "F8_E4M3", shape: vec![e, n_rows, k_cols / 16], bytes: sc_bytes });
                ts.push(RawTensor { name: format!("{lp}.mlp.experts.{nm}_amax"), dtype: "F32", shape: vec![e], bytes: amax_b });
                ts.push(RawTensor { name: format!("{lp}.mlp.experts.{nm}_outer_scale_denominator"), dtype: "F32", shape: vec![1], bytes: denom_b });
            }
        } else {
            // MXFP8 experts: layer 2 uses per-row [E, N, K/32] (as on disk); layer 3 uses 2D [E, N/32, K/32]
            // Include e=0 and e=1 DAZ-safe scales!
            for (nm, n_rows, k_cols) in [("w13_weight", 2 * im, d), ("w2_weight", d, im)] {
                let w_bytes: Vec<u8> = (0..e * n_rows * k_cols)
                    .map(|idx| {
                        let b = ((idx.wrapping_mul(13) + i * 7) & 0x7e) as u8;
                        if b == 0x7f { 0x38 } else { b | if (idx & 1) == 1 { 0x80 } else { 0 } }
                    })
                    .collect();
                let (sc_shape, sc_count) = if i == 2 {
                    (vec![e, n_rows, k_cols / 32], e * n_rows * (k_cols / 32))
                } else {
                    (vec![e, n_rows / 32, k_cols / 32], e * (n_rows / 32) * (k_cols / 32))
                };
                let sc_bytes: Vec<u8> = (0..sc_count)
                    .map(|idx| match idx {
                        0 => 0u8,   // 2^-127 DAZ-safe two-step
                        1 => 1u8,   // 2^-126 DAZ-safe two-step
                        _ => 114u8 + (idx % 6) as u8,
                    })
                    .collect();
                if i == 2 && nm == "w2_weight" {
                    mxfp8_l2_w2 = w_bytes.clone();
                    mxfp8_l2_sc = sc_bytes.clone();
                }
                if i == 3 && nm == "w13_weight" {
                    mxfp8_l3_w13 = w_bytes.clone();
                    mxfp8_l3_sc = sc_bytes.clone();
                }
                ts.push(RawTensor { name: format!("{lp}.mlp.experts.{nm}"), dtype: "F8_E4M3", shape: vec![e, n_rows, k_cols], bytes: w_bytes });
                ts.push(RawTensor { name: format!("{lp}.mlp.experts.{nm}_scale"), dtype: "U8", shape: sc_shape, bytes: sc_bytes });
            }
        }
    }

    if with_visual {
        ts.push(bf16_tensor("model.visual.backbone.proj.weight", vec![8, 8], 999));
    }
    let shard = "model-00001-of-00001.safetensors";
    write_raw_safetensors(&dir.join(shard), &ts);
    let wmap: Vec<(String, Json)> = ts.iter().map(|t| (t.name.clone(), Json::String(shard.into()))).collect();
    let idx_json = Json::Object(vec![("weight_map".into(), Json::Object(wmap))]).to_json();
    std::fs::write(dir.join("model.safetensors.index.json"), idx_json).unwrap();
    if with_mtp {
        write_raw_safetensors(&dir.join("mtp.safetensors"), &[bf16_tensor("mask_embed", vec![d], 777)]);
    }

    Fixture { dir, nvfp4_w13, nvfp4_sc, nvfp4_amax, nvfp4_denom, mxfp8_l2_w2, mxfp8_l2_sc, mxfp8_l3_w13, mxfp8_l3_sc }
}

fn ref_mxfp8_f32(q: u8, e: u8) -> f32 {
    let qf = f8_e4m3_to_f32(q);
    if e < 2 {
        reference::ops::mul(
            reference::ops::mul(qf, f32::from_bits(63 << 23)),
            f32::from_bits((u32::from(e) + 64) << 23),
        )
    } else {
        reference::ops::mul(qf, f32::from_bits(u32::from(e) << 23))
    }
}

#[test]
fn inkling2_hf_mixed_nvfp4_mxfp8_loop_0ulp_gpu_eq_cpu() {
    let _guard = MAPPED_LOCK.lock().unwrap();
    let fx = build_mixed_fixture("mixed-loop", true, true);
    let m_cpu = LlamaModel::load(&fx.dir, Device::Cpu).unwrap();
    let mut m_gpu = LlamaModel::load(&fx.dir, Device::Gpu).unwrap();

    let ik_cpu = m_cpu.inkling2.as_ref().unwrap();
    let ik_gpu = m_gpu.inkling2.as_ref().unwrap();
    assert_eq!(ik_cpu.layers.len(), 4);
    assert_eq!(ik_cpu.loop_layers.len(), 2);

    // Router BF16 widened to F32; layers 0..2 NVFP4 Gguf; layers 2..4 MXFP8 -> BF16 Dense
    for i in 0..4 {
        assert!(matches!(&ik_cpu.layers[i].moe.router, Linear::Dense { w, .. } if w.dtype() == Dtype::F32));
        if i < 2 {
            assert!(matches!(&ik_cpu.layers[i].moe.gate_up, Experts::Gguf { w } if w.format() == GgufFormat::NVFP4));
            assert!(matches!(&ik_cpu.layers[i].moe.down, Experts::Gguf { w } if w.format() == GgufFormat::NVFP4));
        } else {
            assert!(matches!(&ik_cpu.layers[i].moe.gate_up, Experts::Dense { w } if w.dtype() == Dtype::BF16));
            assert!(matches!(&ik_cpu.layers[i].moe.down, Experts::Dense { w } if w.dtype() == Dtype::BF16));
        }
    }

    // 0-ULP check: Layer 0 NVFP4 w13 dequantize vs nvfp4_value formula (with w13 de-interleaving!)
    let (e, im, d) = (4usize, 64usize, 64usize);
    let n = 2 * im;
    let Experts::Gguf { w: ref w0_cpu } = ik_cpu.layers[0].moe.gate_up else { panic!("expected NVFP4") };
    let Experts::Gguf { w: ref w0_gpu } = ik_gpu.layers[0].moe.gate_up else { panic!("expected NVFP4") };
    let deq_cpu = w0_cpu.dequantize(Dtype::F32).to_bits().unwrap();
    let deq_gpu = w0_gpu.dequantize(Dtype::F32).to_bits().unwrap();
    assert_eq!(deq_cpu, deq_gpu, "NVFP4 dequant GPU != CPU");
    for ei in 0..e {
        let s_outer = reference::ops::div(fx.nvfp4_amax[ei], fx.nvfp4_denom);
        for dst_r in 0..n {
            let src_r = if dst_r < im { 2 * dst_r } else { 2 * (dst_r - im) + 1 };
            for blk in 0..(d / 16) {
                let d_byte = fx.nvfp4_sc[(ei * n + src_r) * (d / 16) + blk];
                let sb = reference::ops::mul(reference::ops::mul(0.5_f32, f8_e4m3_to_f32(d_byte)), s_outer).to_bits();
                for j in 0..8 {
                    let b = fx.nvfp4_w13[(ei * n + src_r) * (d / 2) + blk * 8 + j];
                    let i0 = (ei * n + dst_r) * d + blk * 16 + 2 * j;
                    let w0 = nvfp4_value(sb, KVALUES_MXFP4[(b & 0xf) as usize]).to_bits();
                    let w1 = nvfp4_value(sb, KVALUES_MXFP4[(b >> 4) as usize]).to_bits();
                    assert_eq!(deq_cpu[i0], w0, "NVFP4 mismatch at e={ei} r={dst_r} c={}", blk * 16 + 2 * j);
                    assert_eq!(deq_cpu[i0 + 1], w1, "NVFP4 mismatch at e={ei} r={dst_r} c={}", blk * 16 + 2 * j + 1);
                }
            }
        }
    }

    // 0-ULP check: Layer 2 MXFP8 w2 ([E,N,K/32]) & Layer 3 MXFP8 w13 ([E,N/32,K/32], de-interleaved, DAZ-safe e<2)
    let Experts::Dense { w: ref l2_w2 } = ik_cpu.layers[2].moe.down else { panic!("expected Dense BF16") };
    let l2_bits = l2_w2.to_bits().unwrap();
    for ei in 0..e {
        for r in 0..d {
            for c in 0..im {
                let q = fx.mxfp8_l2_w2[(ei * d + r) * im + c];
                let eb = fx.mxfp8_l2_sc[(ei * d + r) * (im / 32) + c / 32];
                let want = u32::from(f32_to_bf16(ref_mxfp8_f32(q, eb)));
                assert_eq!(l2_bits[(ei * d + r) * im + c], want, "MXFP8 L2 mismatch");
            }
        }
    }
    let Experts::Dense { w: ref l3_w13 } = ik_cpu.layers[3].moe.gate_up else { panic!("expected Dense BF16") };
    let l3_bits = l3_w13.to_bits().unwrap();
    for ei in 0..e {
        for dst_r in 0..n {
            let src_r = if dst_r < im { 2 * dst_r } else { 2 * (dst_r - im) + 1 };
            for c in 0..d {
                let q = fx.mxfp8_l3_w13[(ei * n + src_r) * d + c];
                let eb = fx.mxfp8_l3_sc[(ei * (n / 32) + src_r / 32) * (d / 32) + c / 32];
                let want = u32::from(f32_to_bf16(ref_mxfp8_f32(q, eb)));
                assert_eq!(l3_bits[(ei * n + dst_r) * d + c], want, "MXFP8 L3 mismatch");
            }
        }
    }

    // 0-ULP looped forward: Exact GPU == CPU
    let toks = [1u32, 5, 12, 3];
    let log_cpu = m_cpu.forward(&toks, &mut m_cpu.new_cache(), false).unwrap();
    let log_gpu = m_gpu.forward(&toks, &mut m_gpu.new_cache(), false).unwrap();
    assert_eq!(log_cpu.shape(), &[4, 28]);
    assert_eq!(log_cpu.to_bits().unwrap(), log_gpu.to_bits().unwrap(), "Exact forward GPU != CPU");

    // Fast T1 forward on GPU: deterministic repeat-run to_bits(), bounded vs Exact
    m_gpu.exec_mode = ExecMode::Fast;
    let fast1_arr = m_gpu.forward(&toks, &mut m_gpu.new_cache(), false).unwrap();
    let fast2_arr = m_gpu.forward(&toks, &mut m_gpu.new_cache(), false).unwrap();
    assert_eq!(fast1_arr.to_bits().unwrap(), fast2_arr.to_bits().unwrap(), "Fast T1 GPU must be repeat-run deterministic");
    let fast_f32 = fast1_arr.to_vec().unwrap();
    let ex_f32 = log_cpu.to_vec().unwrap();
    for (i, (&fv, &ev)) in fast_f32.iter().zip(&ex_f32).enumerate() {
        assert!(fv.is_finite(), "Fast logit {i} non-finite");
        assert!((fv - ev).abs() <= 0.15, "Fast vs Exact logit {i}: {fv} vs {ev}");
    }
}

#[test]
fn inkling2_hf_to_gguf_streaming_bf16_roundtrip_and_ple_only_refusal() {
    let _guard = MAPPED_LOCK.lock().unwrap();
    let fx = build_mixed_fixture("hf-to-gguf", true, true);
    let out_gguf = fx.dir.join("out.gguf");

    // Pinned string #32: --ple-only refused
    let mut ple_opts = ConvertOptions::new(GgmlType::BF16);
    ple_opts.text_only = true;
    ple_opts.ple_export = PleExportMode::PleOnly;
    let err = convert_hf_dir(&fx.dir, &out_gguf, &ple_opts).unwrap_err();
    assert_eq!(
        err,
        Error::Unsupported("hf-to-gguf: Inkling 2 has no PLE tables; --ple-only is not supported".into())
    );

    // Without --text-only when model.visual.* is present -> refused
    let no_to = ConvertOptions::new(GgmlType::BF16);
    assert!(matches!(convert_hf_dir(&fx.dir, &out_gguf, &no_to), Err(Error::Unsupported(_))));

    // Streaming --outtype bf16 --text-only succeeds & reloads 0-ULP GPU == CPU
    let mut opts = ConvertOptions::new(GgmlType::BF16);
    opts.text_only = true;
    let plan = convert_hf_dir(&fx.dir, &out_gguf, &opts).unwrap();
    assert!(!plan.is_empty());

    let g_cpu = Gguf::open(&out_gguf, Device::Cpu).unwrap();
    let g_gpu = Gguf::open(&out_gguf, Device::Gpu).unwrap();
    let m_gguf_cpu = g_cpu.load_model().unwrap();
    let m_gguf_gpu = g_gpu.load_model().unwrap();
    let m_hf_cpu = LlamaModel::load(&fx.dir, Device::Cpu).unwrap();

    // MXFP8 layers (2, 3) exported to BF16 match HF-loaded BF16 0-ULP
    let ik_g = m_gguf_cpu.inkling2.as_ref().unwrap();
    let ik_h = m_hf_cpu.inkling2.as_ref().unwrap();
    for l in 2..4 {
        let (Experts::Dense { w: wg }, Experts::Dense { w: wh }) = (&ik_g.layers[l].moe.down, &ik_h.layers[l].moe.down) else {
            panic!("expected Dense BF16 on layer {l}");
        };
        assert_eq!(wg.to_bits().unwrap(), wh.to_bits().unwrap(), "exported MXFP8 layer {l} mismatch");
    }

    // Reloaded GGUF forward matches 0-ULP GPU == CPU
    let toks = [1u32, 5, 12, 3];
    let lg_cpu = m_gguf_cpu.forward(&toks, &mut m_gguf_cpu.new_cache(), false).unwrap().to_bits().unwrap();
    let lg_gpu = m_gguf_gpu.forward(&toks, &mut m_gguf_gpu.new_cache(), false).unwrap().to_bits().unwrap();
    assert_eq!(lg_cpu, lg_gpu, "exported GGUF Exact forward GPU != CPU");
}

#[test]
fn inkling2_hf_pinned_errors_and_security_guards() {
    let _guard = MAPPED_LOCK.lock().unwrap();
    // #25: weight_map .. path traversal in nn/weights.rs
    let d25 = make_tmp_dir("err25");
    std::fs::write(d25.join("model.safetensors.index.json"), r#"{"weight_map":{"a":"../evil.safetensors"}}"#).unwrap();
    let e25 = Weights::open_dir(&d25, Device::Cpu).err().unwrap();
    assert_eq!(e25, Error::Format("weight_map file name \"../evil.safetensors\" contains forbidden path traversal".into()));
    let _ = std::fs::remove_dir_all(&d25);

    // #25 (mtp.safetensors symlink confinement escape)
    let fx_mtp = build_mixed_fixture("err25-mtp", false, false);
    let outside = make_tmp_dir("outside-mtp");
    std::fs::write(outside.join("secret.safetensors"), b"x").unwrap();
    std::os::unix::fs::symlink(outside.join("secret.safetensors"), fx_mtp.dir.join("mtp.safetensors")).unwrap();
    let e_mtp = LlamaModel::load(&fx_mtp.dir, Device::Cpu).err().unwrap();
    assert_eq!(e_mtp, Error::Format("weight_map file name \"mtp.safetensors\" contains forbidden path traversal".into()));
    let _ = std::fs::remove_dir_all(&outside);

    // #26: NVFP4 non-finite or <=0 scale (HF loader & gguf/scale.rs)
    for bad_val in [0.0_f32, -1.0_f32, f32::NAN, f32::INFINITY] {
        let fx26 = build_mixed_fixture("err26-hf", false, false);
        let shard_path = fx26.dir.join("model-00001-of-00001.safetensors");
        let st = rustymetal::safetensors::SafeTensors::open(&shard_path, Device::Cpu).unwrap();
        let mut rebuilt = Vec::new();
        for t in st.tensors() {
            let mut bytes = st.raw_bytes(&t.name).unwrap();
            if t.name == "model.llm.layers.0.mlp.experts.w13_weight_amax" {
                bytes[0..4].copy_from_slice(&bad_val.to_le_bytes());
            }
            let dt: &'static str = match t.dtype.as_str() {
                "BF16" => "BF16", "F32" => "F32", "U8" => "U8", "F8_E4M3" => "F8_E4M3", _ => "BF16",
            };
            rebuilt.push(RawTensor { name: t.name.clone(), dtype: dt, shape: t.shape.clone(), bytes });
        }
        drop(st);
        write_raw_safetensors(&shard_path, &rebuilt);
        let e26 = LlamaModel::load(&fx26.dir, Device::Cpu).err().unwrap();
        assert_eq!(
            e26,
            Error::Format(format!(
                "inkling2 hf: NVFP4 scale \"model.llm.layers.0.mlp.experts.w13_weight_amax\" non-finite or <=0 ({bad_val})"
            ))
        );
    }

    // #26 via gguf/scale.rs is directly unit-tested in `gguf::scale::tests::nvfp4_tensor_scale_rejects_non_finite_or_non_positive`.

    // #27: unsupported quant in hf_quant_config.json
    let fx27 = build_mixed_fixture("err27", false, false);
    let hqc = std::fs::read_to_string(fx27.dir.join("hf_quant_config.json")).unwrap().replace("\"nvfp4\"", "\"int4\"");
    std::fs::write(fx27.dir.join("hf_quant_config.json"), hqc).unwrap();
    let e27 = LlamaModel::load(&fx27.dir, Device::Cpu).err().unwrap();
    assert_eq!(e27, Error::Unsupported("inkling2 hf: unsupported quant \"int4\" for \"model.llm.layers.0.mlp.experts.w13_weight\"".into()));

    // #28: invalid MXFP8 scale (0xff NaN byte AND non-[32,32] shape)
    let fx28 = build_mixed_fixture("err28-ff", false, false);
    let shard28 = fx28.dir.join("model-00001-of-00001.safetensors");
    let st = rustymetal::safetensors::SafeTensors::open(&shard28, Device::Cpu).unwrap();
    let mut rebuilt = Vec::new();
    for t in st.tensors() {
        let mut bytes = st.raw_bytes(&t.name).unwrap();
        if t.name == "model.llm.layers.2.mlp.experts.w13_weight_scale" {
            bytes[0] = 0xff;
        }
        let dt: &'static str = match t.dtype.as_str() {
            "BF16" => "BF16", "F32" => "F32", "U8" => "U8", "F8_E4M3" => "F8_E4M3", _ => "BF16",
        };
        rebuilt.push(RawTensor { name: t.name.clone(), dtype: dt, shape: t.shape.clone(), bytes });
    }
    drop(st);
    write_raw_safetensors(&shard28, &rebuilt);
    let e28 = LlamaModel::load(&fx28.dir, Device::Cpu).err().unwrap();
    assert_eq!(e28, Error::Format("inkling2 hf: \"model.llm.layers.2.mlp.experts.w13_weight\" invalid MXFP8 scale (0xff NaN or non-[32,32] shape)".into()));

    // #28 non-[32,32] shape in hf_quant_config.json
    let fx28s = build_mixed_fixture("err28-shape", false, false);
    let hqc = std::fs::read_to_string(fx28s.dir.join("hf_quant_config.json")).unwrap().replace("[32, 32]", "[16, 16]");
    std::fs::write(fx28s.dir.join("hf_quant_config.json"), hqc).unwrap();
    let e28s = LlamaModel::load(&fx28s.dir, Device::Cpu).err().unwrap();
    assert_eq!(e28s, Error::Format("inkling2 hf: \"model.llm.layers.2.mlp.experts.w13_weight\" invalid MXFP8 scale (0xff NaN or non-[32,32] shape)".into()));

    // #29: missing companion quant tensor
    let fx29 = build_mixed_fixture("err29", false, false);
    let shard29 = fx29.dir.join("model-00001-of-00001.safetensors");
    let st = rustymetal::safetensors::SafeTensors::open(&shard29, Device::Cpu).unwrap();
    let rebuilt: Vec<RawTensor> = st.tensors().iter().filter(|t| t.name != "model.llm.layers.0.mlp.experts.w13_weight_amax").map(|t| {
        let dt: &'static str = match t.dtype.as_str() {
            "BF16" => "BF16", "F32" => "F32", "U8" => "U8", "F8_E4M3" => "F8_E4M3", _ => "BF16",
        };
        RawTensor { name: t.name.clone(), dtype: dt, shape: t.shape.clone(), bytes: st.raw_bytes(&t.name).unwrap() }
    }).collect();
    drop(st);
    write_raw_safetensors(&shard29, &rebuilt);
    let e29 = LlamaModel::load(&fx29.dir, Device::Cpu).err().unwrap();
    assert_eq!(e29, Error::Format("inkling2 hf: missing companion quant tensor \"model.llm.layers.0.mlp.experts.w13_weight_amax\"".into()));

    // #30: loop_config.is_varloop = true unsupported
    let fx30 = build_mixed_fixture("err30", false, false);
    let c30 = std::fs::read_to_string(fx30.dir.join("config.json")).unwrap().replace("\"is_varloop\": false", "\"is_varloop\": true");
    std::fs::write(fx30.dir.join("config.json"), c30).unwrap();
    let e30 = LlamaModel::load(&fx30.dir, Device::Cpu).err().unwrap();
    assert_eq!(e30, Error::Unsupported("inkling2 hf: loop_config.is_varloop = true unsupported".into()));

    // #31: unexpected non-visual / non-mtp tensor
    let fx31 = build_mixed_fixture("err31", false, false);
    let shard31 = fx31.dir.join("model-00001-of-00001.safetensors");
    let st = rustymetal::safetensors::SafeTensors::open(&shard31, Device::Cpu).unwrap();
    let mut rebuilt: Vec<RawTensor> = st.tensors().iter().map(|t| {
        let dt: &'static str = match t.dtype.as_str() {
            "BF16" => "BF16", "F32" => "F32", "U8" => "U8", "F8_E4M3" => "F8_E4M3", _ => "BF16",
        };
        RawTensor { name: t.name.clone(), dtype: dt, shape: t.shape.clone(), bytes: st.raw_bytes(&t.name).unwrap() }
    }).collect();
    drop(st);
    rebuilt.push(bf16_tensor("model.llm.rogue_tensor", vec![4], 42));
    write_raw_safetensors(&shard31, &rebuilt);
    let e31 = LlamaModel::load(&fx31.dir, Device::Cpu).err().unwrap();
    assert_eq!(e31, Error::Unsupported("inkling2 hf: unexpected tensor \"model.llm.rogue_tensor\" (\"BF16\")".into()));
}

#[test]
fn nvfp4_from_planes_and_daz_safe_mxfp8_edge_cases() {
    // GgufWeight::from_nvfp4_planes happy path & validation errors (compact META [N, 1 + K/64])
    // word 0 = row_scale_2 (1.0f32), word 1 = 4x 0x40 UE4M3 (ue4m3_to_f32(0x40) == 1.0f32).
    let qs = Array::from_indices(&[0x7654_3210u32; 8], &[1, 8], Device::Cpu).unwrap();
    let meta = Array::from_indices(&[1.0_f32.to_bits(), 0x4040_4040u32], &[1, 2], Device::Cpu).unwrap();
    let w = GgufWeight::from_nvfp4_planes(vec![1, 64], qs.clone(), meta.clone()).unwrap();
    let vals = w.dequantize(Dtype::F32).to_vec().unwrap();
    assert_eq!(vals.len(), 64);
    for (idx, &v) in vals.iter().enumerate() {
        let nib = idx % 8;
        assert_eq!(v.to_bits(), nvfp4_value(1.0_f32.to_bits(), KVALUES_MXFP4[nib]).to_bits());
    }
    // Reject bad shape / dtype / device
    assert!(GgufWeight::from_nvfp4_planes(vec![1, 32], qs.clone(), meta.clone()).is_err());
    assert!(GgufWeight::from_nvfp4_planes(vec![1, 64], meta.clone(), meta.clone()).is_err());
    let qs_gpu = qs.on(Device::Gpu);
    assert!(GgufWeight::from_nvfp4_planes(vec![1, 64], qs_gpu, meta).is_err());

    // DAZ-safe e=0 (2^-127) MXFP8: 448.0 * 2^-127 = 7 * 2^-121 (exact normal f32, non-zero BF16)
    let v_e0 = ref_mxfp8_f32(0x7e, 0);
    assert!(v_e0 > 0.0 && v_e0.is_normal());
    assert_eq!(v_e0.to_bits(), (7.0_f32 * f32::from_bits(6 << 23)).to_bits()); // 7 * 2^-121
    assert_ne!(f32_to_bf16(v_e0), 0);
}

#[test]
fn inkling2_hf_detaches_mapped_windows_and_releases_quant_pages() {
    if std::env::var_os("RUSTYMETAL_INKLING2_HF_MAPPED_ISOLATED").is_none() {
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .env("RUSTYMETAL_INKLING2_HF_MAPPED_ISOLATED", "1")
            .args(["--exact", "hf_mixed::inkling2_hf_detaches_mapped_windows_and_releases_quant_pages", "--nocapture"])
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(out.status.success() && stdout.contains("1 passed"), "stdout:\n{stdout}\nstderr:\n{}", String::from_utf8_lossy(&out.stderr));
    } else {
        let _guard = MAPPED_LOCK.lock().unwrap();
        let fx = build_mixed_fixture("detach-mapped", true, true);
    assert_eq!(rustymetal::alloc::mapped_bytes(), 0, "baseline mapped_bytes must be 0");

    // 1. Standard LlamaModel::load drops Weights after detaching floats -> 0 pinned mapped bytes.
    let m_gpu = LlamaModel::load(&fx.dir, Device::Gpu).unwrap();
    assert_eq!(m_gpu.weight_bytes_split().1, 0, "no model weight may retain mapped window storage");
    assert_eq!(
        rustymetal::alloc::mapped_bytes(),
        0,
        "LlamaModel::load must not pin raw FileImage mapped windows after dropping Weights"
    );
    drop(m_gpu);

    // 2. Direct Weights::open_dir + load_with_weights proves raw quant pages are released via madvise.
    let w = Weights::open_dir(&fx.dir, Device::Gpu).unwrap();
    let m_direct = LlamaModel::load_with_weights(&fx.dir, &w, Device::Gpu).unwrap();
    let released = w.released_bytes();
    assert!(released > 0, "expected w.released_bytes() > 0 after repacking NVFP4/MXFP8, got 0");
    drop(w);
    assert_eq!(m_direct.weight_bytes_split().1, 0);
    assert_eq!(
        rustymetal::alloc::mapped_bytes(),
        0,
        "dropping Weights after load_with_weights must leave 0 mapped_bytes"
    );
    drop(m_direct);

    // 3. Should-fix #2: checked config overflow on untrusted loop_config.num_passes
    let fx_ovf = build_mixed_fixture("cfg-ovf", false, false);
    let c_ovf = std::fs::read_to_string(fx_ovf.dir.join("config.json"))
        .unwrap()
        .replace("\"num_passes\": 2", "\"num_passes\": 18446744073709551615");
    std::fs::write(fx_ovf.dir.join("config.json"), c_ovf).unwrap();
    assert!(matches!(LlamaModel::load(&fx_ovf.dir, Device::Cpu), Err(Error::Format(_))));

    // 4. Should-fix #4: hf-to-gguf refuses overwriting config.json / hf_quant_config.json
    let mut opts = ConvertOptions::new(GgmlType::BF16);
    opts.text_only = true;
    assert!(matches!(
        convert_hf_dir(&fx.dir, &fx.dir.join("config.json"), &opts),
        Err(Error::InvalidArgument(_))
    ));
        assert!(matches!(
            convert_hf_dir(&fx.dir, &fx.dir.join("hf_quant_config.json"), &opts),
            Err(Error::InvalidArgument(_))
        ));
    }
}

#[test]
#[ignore = "requires local HF model dir"]
fn real_inkling2_hf_tokenizer_and_ple_only_smoke() {
    let dir = std::env::var("RUSTYMETAL_INKLING2_HF_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            let base = std::env::var("RMX_HF_MODELS_DIR")
                .expect("RMX_HF_MODELS_DIR must be set to run this ignored test");
            PathBuf::from(base).join("Inkling-2-Mini")
        });
    assert!(dir.is_dir(), "missing local HF Inkling-2-Mini dir at {}", dir.display());
    let hash = rustymetal::hf_to_gguf::dir_pre_tokenizer_hash(&dir).unwrap();
    assert_eq!(hash.len(), 64);
    let out = std::env::temp_dir().join(format!("rmx-ink2-real-ple-{}.gguf", std::process::id()));
    let mut opts = ConvertOptions::new(GgmlType::BF16);
    opts.text_only = true;
    opts.ple_export = PleExportMode::PleOnly;
    let err = convert_hf_dir(&dir, &out, &opts).unwrap_err();
    assert_eq!(
        err,
        Error::Unsupported("hf-to-gguf: Inkling 2 has no PLE tables; --ple-only is not supported".into())
    );
}
