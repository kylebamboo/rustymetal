//! Gate 0 (`inkling2-wsp-multirecord-and-mixed-hf`) probe, scoped-detach, and mixed-HF proof suite:
//! - Logits-free layer-filtered `probe_inkling2_accum_only` & `probe_inkling2_router_only`
//!   0-ULP GPU==CPU & 0-ULP vs `probe_inkling2_step` + zero buffer leak.
//! - Scoped detach (`detach_mapped_float_wsp_targets_for`) on BF16 Inkling 2 GGUF + `replay_edits_json`.
//! - Mixed HF Inkling 2 load, `TargetKey::hf_tensor_name_for`, decoupled read-only header scan
//!   (`replay_edits_json`), fail-closed `--save-checkpoint` / dir-out `apply-edits` /
//!   `save_patched_safetensors`, and pure-BF16 HF `--save-checkpoint` preservation.

use super::tmp_path::TmpPath;
use super::{Ink2FixtureOpts, write_ink2_gguf};
use reference::fp::f32_to_bf16;
use rustymetal::finetune::PatchOpts;
use rustymetal::finetune::export::{MIXED_HF_SAVE_CHECKPOINT_ERR, save_patched_safetensors};
use rustymetal::gguf::{GgmlType, Gguf};
use rustymetal::inkling2::{
    WspProbeTarget, probe_inkling2_accum_only, probe_inkling2_accum_only_with_router,
    probe_inkling2_router_only, probe_inkling2_step,
};
use rustymetal::json::{self, Json};
use rustymetal::moe::Experts;
use rustymetal::nn::{Linear, LlamaModel};
use rustymetal::wsp::report::{MoeTensorLayout, replay_edits_json};
use rustymetal::wsp::{
    ColumnTarget, EditOp, ExpertTarget, TargetKey, WeightEditSession,
    detach_mapped_float_wsp_targets_for,
};
use rustymetal::{Device, Error};
use std::path::Path;
use std::process::{Command, Output};
use std::sync::atomic::Ordering;

fn run_wsp(args: &[&str]) -> Output {
    let mut full = vec!["wsp"];
    full.extend_from_slice(args);
    Command::new(env!("CARGO_BIN_EXE_rustymetal")).args(&full).output().unwrap()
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
                (
                    "shape".into(),
                    Json::Array(t.shape.iter().map(|&d| Json::from_u64(d as u64)).collect()),
                ),
                (
                    "data_offsets".into(),
                    Json::Array(vec![Json::from_u64(begin as u64), Json::from_u64(end as u64)]),
                ),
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

fn bf16_bytes(n: usize, seed: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity(n * 2);
    for i in 0..n {
        let x = ((i as u32).wrapping_mul(2654435761) ^ seed) as f32 / (u32::MAX as f32) - 0.5;
        out.extend_from_slice(&f32_to_bf16(x * 0.25).to_le_bytes());
    }
    out
}

fn f32_bytes(n: usize, seed: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity(n * 4);
    for i in 0..n {
        let x = ((i as u32).wrapping_mul(2246822519) ^ seed) as f32 / (u32::MAX as f32) - 0.5;
        out.extend_from_slice(&(x * 0.2).to_le_bytes());
    }
    out
}

fn bf16_t(name: impl Into<String>, shape: Vec<usize>, seed: u32) -> RawTensor {
    let n: usize = shape.iter().product();
    RawTensor { name: name.into(), dtype: "BF16", shape, bytes: bf16_bytes(n, seed) }
}

fn f32_t(name: impl Into<String>, shape: Vec<usize>, seed: u32) -> RawTensor {
    let n: usize = shape.iter().product();
    RawTensor { name: name.into(), dtype: "F32", shape, bytes: f32_bytes(n, seed) }
}

/// Write a tiny 2-layer looped Inkling 2 HF safetensors directory (`mixed == true` uses MXFP8
/// layer 1 + `hf_quant_config.json` + `quantization_config`; `mixed == false` is pure BF16).
fn write_tiny_inkling2_hf_dir(dir: &Path, mixed: bool) {
    std::fs::create_dir_all(dir).unwrap();
    let (d, h, hkv, hd, d_rel, rel_ext, swa_w, k_conv) = (32, 2, 1, 16, 4, 8, 8, 4);
    let (q_dim, kv_dim, rel_dim) = (h * hd, hkv * hd, h * d_rel);
    let (e, im, vocab, vocab_unpad, gate_rank) = (2, 32, 32, 28, 4);
    let q_cfg = if mixed {
        r#""quantization_config": {"quant_method": "inkling2"},"#
    } else {
        ""
    };
    let cfg = format!(
        r#"{{
  "model_type": "inkling2_loop",
  "architectures": ["Inkling2LoopForConditionalGeneration"],
  {q_cfg}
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

    if mixed {
        let hqc = r#"{
  "quant_method": "inkling2",
  "model": {
    "parameter_groups": [
      {
        "compute_dtype": "mxfp8",
        "weight_block_shape": [32, 32],
        "weight_transform": "mxfp8_nearest",
        "tensors": [
          "model.llm.layers.1.mlp.experts.w13_weight",
          "model.llm.layers.1.mlp.experts.w2_weight"
        ]
      }
    ]
  }
}"#;
        std::fs::write(dir.join("hf_quant_config.json"), hqc).unwrap();
    }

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
            let q_cnt = if is_swa { 1 } else { 3 };
            ts.push(f32_t(format!("{p}attn_res.attn_queries.{}", i - 1), vec![q_cnt, d], seed + 20));
        }
        ts.push(f32_t(format!("{p}attn_res.mlp_queries.{i}"), vec![1, d], seed + 21));
        ts.push(f32_t(format!("{lp}.mlp_norm.weight"), vec![d], seed + 22));
        ts.push(bf16_t(format!("{lp}.mlp.gate.weight"), vec![e, d], seed + 23));

        if mixed && i == 1 {
            // MXFP8 layer 1: F8_E4M3 weights + U8 scales (e = 127 => 2^0 = 1.0).
            let w13_n = e * 2 * im * d;
            let w2_n = e * d * im;
            ts.push(RawTensor {
                name: format!("{lp}.mlp.experts.w13_weight"),
                dtype: "F8_E4M3",
                shape: vec![e, 2 * im, d],
                bytes: vec![0x30u8; w13_n],
            });
            ts.push(RawTensor {
                name: format!("{lp}.mlp.experts.w13_weight_scale"),
                dtype: "U8",
                shape: vec![e, 2 * im, d / 32],
                bytes: vec![127u8; e * 2 * im * (d / 32)],
            });
            ts.push(RawTensor {
                name: format!("{lp}.mlp.experts.w2_weight"),
                dtype: "F8_E4M3",
                shape: vec![e, d, im],
                bytes: vec![0x30u8; w2_n],
            });
            ts.push(RawTensor {
                name: format!("{lp}.mlp.experts.w2_weight_scale"),
                dtype: "U8",
                shape: vec![e, d, im / 32],
                bytes: vec![127u8; e * d * (im / 32)],
            });
        } else {
            ts.push(bf16_t(format!("{lp}.mlp.experts.w13_weight"), vec![e, 2 * im, d], seed + 24));
            ts.push(bf16_t(format!("{lp}.mlp.experts.w2_weight"), vec![e, d, im], seed + 25));
        }
    }

    // Loop controllers for core layer 1 (core_start = 1, core_end = 2 => core_len = 1).
    ts.push(f32_t(format!("{p}middle_cycle_cross_pass_queries"), vec![2, d], 900));
    ts.push(f32_t(format!("{p}middle_cycle_cross_pass_kv_queries"), vec![2, d], 901));
    for (ci, name) in ["attn", "k", "v", "mlp"].iter().enumerate() {
        let base = 910 + (ci as u32) * 10;
        let cp = format!("{p}layers.1.controllers.{name}");
        ts.push(bf16_t(format!("{cp}.down_weight"), vec![gate_rank, 2 * d], base));
        ts.push(bf16_t(format!("{cp}.gain_weight"), vec![d, gate_rank], base + 1));
        ts.push(bf16_t(format!("{cp}.forget_weight"), vec![d, gate_rank], base + 2));
    }

    write_raw_safetensors(&dir.join("model.safetensors"), &ts);
}

#[test]
fn probe_inkling2_accum_only_0ulp_parity_and_zero_leak() {
    let _exclusive = super::GLOBAL_COUNTERS_LOCK.write().unwrap();
    let dir = TmpPath::dir("wsp-ink2", "accum-only");
    let path = dir.join("ink2_float_moe.gguf");
    let mut opts = Ink2FixtureOpts::small_mixed();
    opts.float_moe_layers = vec![false, false, true, true, false, false];
    write_ink2_gguf(&path, &opts);

    let toks = [1u32, 3, 5, 7, 9, 11];
    let target_layer = 2usize; // core layer -> 3 virtual slots

    rustymetal::alloc::clear_cache();
    {
        let mg = Gguf::open(&path, Device::Gpu).unwrap().load_model().unwrap();
        let mc = Gguf::open(&path, Device::Cpu).unwrap().load_model().unwrap();

        let router_bits = |rows: &[Vec<(u16, f32)>]| -> Vec<Vec<(u16, u32)>> {
            rows.iter()
                .map(|r| r.iter().map(|&(i, w)| (i, w.to_bits())).collect())
                .collect()
        };

        for qpos in [&[1usize, 2, 3][..], &[0usize, 2, 5][..]] {
            for (target, include_moe) in [
                (WspProbeTarget::Attention, false),
                (WspProbeTarget::Moe, true),
                (WspProbeTarget::Moe, false),
            ] {
                let full_g = probe_inkling2_step(&mg, &toks, qpos, target).unwrap();
                let acc_g =
                    probe_inkling2_accum_only(&mg, &toks, qpos, target, target_layer, include_moe)
                        .unwrap();
                let acc_c =
                    probe_inkling2_accum_only(&mc, &toks, qpos, target, target_layer, include_moe)
                        .unwrap();

                assert_eq!(acc_g.slots.len(), 3, "core layer 2 must tap exactly 3 virtual slots");
                assert_eq!(acc_g.slots.len(), acc_c.slots.len());
                for (sg, sc) in acc_g.slots.iter().zip(&acc_c.slots) {
                    assert_eq!(sg.phys_layer, target_layer);
                    assert_eq!(sg.slot_il, sc.slot_il);
                    let ref_slot = &full_g.accum.slots[sg.slot_il];
                    assert_eq!(ref_slot.phys_layer, target_layer);

                    let g_bits: Vec<u64> = sg.contrast_mean.iter().map(|x| x.to_bits()).collect();
                    let c_bits: Vec<u64> = sc.contrast_mean.iter().map(|x| x.to_bits()).collect();
                    let r_bits: Vec<u64> =
                        ref_slot.contrast_mean.iter().map(|x| x.to_bits()).collect();
                    assert_eq!(g_bits, c_bits, "accum_only contrast_mean GPU != CPU");
                    assert_eq!(g_bits, r_bits, "accum_only contrast_mean != probe_inkling2_step");

                    let gr = router_bits(&sg.router_sparse);
                    let cr = router_bits(&sc.router_sparse);
                    let rr = router_bits(&ref_slot.router_sparse);
                    assert_eq!(
                        gr, cr,
                        "accum_only router_sparse slot {} GPU != CPU",
                        sg.slot_il
                    );
                    assert_eq!(
                        gr, rr,
                        "accum_only router_sparse slot {} != probe_inkling2_step",
                        sg.slot_il
                    );

                    if target == WspProbeTarget::Attention {
                        let go: Vec<u64> =
                            sg.pre_o_mean.as_ref().unwrap().iter().map(|x| x.to_bits()).collect();
                        let co: Vec<u64> =
                            sc.pre_o_mean.as_ref().unwrap().iter().map(|x| x.to_bits()).collect();
                        let ro: Vec<u64> = ref_slot
                            .pre_o_mean
                            .as_ref()
                            .unwrap()
                            .iter()
                            .map(|x| x.to_bits())
                            .collect();
                        assert_eq!(go, co, "accum_only pre_o_mean GPU != CPU");
                        assert_eq!(go, ro, "accum_only pre_o_mean != probe_inkling2_step");
                        assert!(sg.moe_uncond_mean.is_none());
                    } else if include_moe {
                        let gm = sg.moe_uncond_mean.as_ref().unwrap();
                        let cm = sc.moe_uncond_mean.as_ref().unwrap();
                        let rm = ref_slot.moe_uncond_mean.as_ref().unwrap();
                        assert_eq!(gm.len(), cm.len());
                        assert_eq!(gm.len(), rm.len());
                        for e in 0..gm.len() {
                            let gb: Vec<u64> = gm[e].iter().map(|x| x.to_bits()).collect();
                            let cb: Vec<u64> = cm[e].iter().map(|x| x.to_bits()).collect();
                            let rb: Vec<u64> = rm[e].iter().map(|x| x.to_bits()).collect();
                            assert_eq!(gb, cb, "moe_uncond_mean expert {e} GPU != CPU");
                            assert_eq!(gb, rb, "moe_uncond_mean expert {e} != probe_inkling2_step");
                        }
                    } else {
                        assert!(
                            sg.moe_uncond_mean.is_none(),
                            "include_moe=false must skip moe_act"
                        );
                    }
                }

                // `probe_inkling2_accum_only_with_router` must match CPU and `probe_inkling2_step`
                // 0-ULP on every tapped slot's `router_sparse` and all-slot routers.
                let (wr_g, wr_routers_g) = probe_inkling2_accum_only_with_router(
                    &mg,
                    &toks,
                    qpos,
                    target,
                    target_layer,
                    include_moe,
                )
                .unwrap();
                let (wr_c, wr_routers_c) = probe_inkling2_accum_only_with_router(
                    &mc,
                    &toks,
                    qpos,
                    target,
                    target_layer,
                    include_moe,
                )
                .unwrap();
                assert_eq!(wr_g.slots.len(), 3);
                assert_eq!(wr_g.slots.len(), wr_c.slots.len());
                for (sg, sc) in wr_g.slots.iter().zip(&wr_c.slots) {
                    assert_eq!(sg.phys_layer, target_layer);
                    assert_eq!(sg.slot_il, sc.slot_il);
                    let ref_slot = &full_g.accum.slots[sg.slot_il];
                    let g_bits: Vec<u64> = sg.contrast_mean.iter().map(|x| x.to_bits()).collect();
                    let c_bits: Vec<u64> = sc.contrast_mean.iter().map(|x| x.to_bits()).collect();
                    let r_bits: Vec<u64> =
                        ref_slot.contrast_mean.iter().map(|x| x.to_bits()).collect();
                    assert_eq!(g_bits, c_bits, "accum_only_with_router contrast_mean GPU != CPU");
                    assert_eq!(
                        g_bits, r_bits,
                        "accum_only_with_router contrast_mean != probe_inkling2_step"
                    );
                    let gr = router_bits(&sg.router_sparse);
                    let cr = router_bits(&sc.router_sparse);
                    let rr = router_bits(&ref_slot.router_sparse);
                    assert_eq!(
                        gr, cr,
                        "accum_only_with_router slot {} router_sparse GPU != CPU",
                        sg.slot_il
                    );
                    assert_eq!(
                        gr, rr,
                        "accum_only_with_router slot {} router_sparse != probe_inkling2_step",
                        sg.slot_il
                    );
                }
                assert_eq!(wr_routers_g.len(), full_g.accum.n_slots);
                assert_eq!(wr_routers_c.len(), full_g.accum.n_slots);
                for il in 0..full_g.accum.n_slots {
                    assert_eq!(
                        router_bits(&wr_routers_g[il]),
                        router_bits(&wr_routers_c[il]),
                        "accum_only_with_router all-slot router {il} GPU != CPU"
                    );
                    assert_eq!(
                        router_bits(&wr_routers_g[il]),
                        router_bits(&full_g.accum.slots[il].router_sparse),
                        "accum_only_with_router all-slot router {il} != probe_inkling2_step"
                    );
                }
            }

            // Router-only probe must match `probe_inkling2_step` 0-ULP across all virtual slots.
            let full_r = probe_inkling2_step(&mg, &toks, qpos, WspProbeTarget::Attention).unwrap();
            let r_only_g = probe_inkling2_router_only(&mg, &toks, qpos).unwrap();
            let r_only_c = probe_inkling2_router_only(&mc, &toks, qpos).unwrap();
            assert_eq!(r_only_g.len(), full_r.accum.n_slots);
            for il in 0..r_only_g.len() {
                assert_eq!(router_bits(&r_only_g[il]), router_bits(&r_only_c[il]));
                assert_eq!(
                    router_bits(&r_only_g[il]),
                    router_bits(&full_r.accum.slots[il].router_sparse)
                );
            }
        }
    }
    rustymetal::alloc::clear_cache();
    assert_eq!(
        rustymetal::alloc::live_buffers(),
        0,
        "live_buffers() must be 0 after drop+clear_cache"
    );
    assert_eq!(rustymetal::alloc::live_bytes(), 0, "live_bytes() must be 0 after drop+clear_cache");
    assert_eq!(
        kernels::metal::HOSTMEM_MAPPED_LIVE.load(Ordering::SeqCst),
        0,
        "HOSTMEM_MAPPED_LIVE must be 0 after drop+clear_cache"
    );
}

#[test]
fn scoped_detach_on_bf16_gguf_and_replay_edits_json() {
    let _shared = super::GLOBAL_COUNTERS_LOCK.read().unwrap();
    let dir = TmpPath::dir("wsp-ink2", "scoped-detach");
    let path = dir.join("pure_bf16.gguf");
    let mut opts = Ink2FixtureOpts::small_mixed();
    opts.quant_non_targets = false;
    opts.float_moe_layers = vec![true; 6];
    opts.float_ty = GgmlType::BF16;
    write_ink2_gguf(&path, &opts);

    let g = Gguf::open(&path, Device::Gpu).unwrap();
    assert!(g.is_mapped());
    let mut model = g.load_model().unwrap();
    drop(g);

    // Scoped detach for `--target attention` on layer 1 detaches ONLY layer 1's `o_proj`.
    let count = detach_mapped_float_wsp_targets_for(&mut model, Some(&[1]), true, false).unwrap();
    assert_eq!(count, 1, "expected exactly 1 tensor (layer 1 o_proj) detached");

    let ink = model.inkling2.as_ref().unwrap();
    for (ip, layer) in ink.layers.iter().enumerate() {
        let Linear::Dense { w: wo, .. } = &layer.o_proj else { panic!() };
        let Experts::Dense { w: wm } = &layer.moe.down else { panic!() };
        if ip == 1 {
            assert!(!wo.is_mapped_weight(), "layer 1 o_proj must be detached");
        } else {
            assert!(wo.is_mapped_weight(), "untouched layer {ip} o_proj must stay mapped");
        }
        assert!(
            wm.is_mapped_weight(),
            "layer {ip} moe.down must stay mapped under --target attention"
        );
    }

    // Editing detached layer 1 AttnOut succeeds; untouched mapped layer 0 AttnOut / layer 1 MoeDown refuse!
    let mut sess = WeightEditSession::new(&model).unwrap();
    sess.apply(
        &mut model,
        &EditOp::ScaleColumns {
            layer: 1,
            target: ColumnTarget::AttnOut,
            cols: vec![0, 1],
            scale: 0.5,
        },
    )
    .unwrap();
    let edits_text = sess.edits_json();

    let err_l0 = sess
        .apply(
            &mut model,
            &EditOp::ScaleColumns {
                layer: 0,
                target: ColumnTarget::AttnOut,
                cols: vec![0],
                scale: 0.5,
            },
        )
        .unwrap_err();
    assert!(matches!(err_l0, Error::Unsupported(ref s) if s.contains("is file-mapped")));

    // Opt in to routed experts so `check_exclusivity` (not safe-target policy) refuses mapped moe.down.
    sess.set_allow_routed_experts(true);
    let err_moe = sess
        .apply(
            &mut model,
            &EditOp::ScaleExpertColumns {
                layer: 1,
                target: ExpertTarget::MoeDown,
                expert: 0,
                cols: vec![0],
                scale: 0.5,
            },
        )
        .unwrap_err();
    assert!(matches!(err_moe, Error::Unsupported(ref s) if s.contains("is file-mapped")));

    // `replay_edits_json` pre-scans `parsed_ops` and detaches ONLY layer 1 o_proj on a fresh GGUF load.
    let mut fresh = Gguf::open(&path, Device::Gpu).unwrap().load_model().unwrap();
    let _replayed = replay_edits_json(&mut fresh, None, &edits_text).unwrap();
    let fresh_ink = fresh.inkling2.as_ref().unwrap();
    for (ip, layer) in fresh_ink.layers.iter().enumerate() {
        let Linear::Dense { w: wo, .. } = &layer.o_proj else { panic!() };
        let Experts::Dense { w: wm } = &layer.moe.down else { panic!() };
        assert_eq!(wo.is_mapped_weight(), ip != 1, "replay must detach only layer 1 o_proj");
        assert!(wm.is_mapped_weight(), "replay must leave layer {ip} moe.down mapped");
    }
}

#[test]
fn mixed_hf_inkling2_load_replay_and_save_checkpoint_refusal() {
    let _shared = super::GLOBAL_COUNTERS_LOCK.read().unwrap();
    let dir = TmpPath::dir("wsp-ink2", "mixed-hf");

    // 1. `TargetKey::hf_tensor_name_for` Inkling 2 vs legacy names.
    assert_eq!(
        TargetKey::AttnOut(12).hf_tensor_name_for("model.llm.", MoeTensorLayout::FusedV5, true),
        "model.llm.layers.12.attn.wo_ud.weight"
    );
    assert_eq!(
        TargetKey::MoeDown(20, 3).hf_tensor_name_for("model.llm.", MoeTensorLayout::FusedV5, true),
        "model.llm.layers.20.mlp.experts.w2_weight"
    );
    assert_eq!(
        TargetKey::AttnOut(12).hf_tensor_name("model.", MoeTensorLayout::FusedV5),
        "model.layers.12.self_attn.o_proj.weight"
    );
    assert_eq!(
        TargetKey::MoeDown(20, 3).hf_tensor_name("model.", MoeTensorLayout::FusedV5),
        "model.layers.20.mlp.experts.down_proj"
    );

    let mixed_dir = dir.join("ink2_mixed_hf");
    write_tiny_inkling2_hf_dir(&mixed_dir, true);
    let pure_dir = dir.join("ink2_pure_bf16_hf");
    write_tiny_inkling2_hf_dir(&pure_dir, false);

    let spans = dir.join("spans.jsonl");
    std::fs::write(
        &spans,
        "{\"prompt_tokens\":[1,3,5,7,9,11],\"neg_span\":[3,6],\"pos_span\":[0,3]}\n",
    )
    .unwrap();

    // 2. Mixed HF Inkling 2 `wsp edit` (without `--save-checkpoint`) succeeds and writes Inkling 2 HF tensor names.
    let out_mixed = dir.join("out_mixed");
    let r_edit = run_wsp(&[
        "edit",
        "--model",
        mixed_dir.to_str().unwrap(),
        "--contrastive-spans",
        spans.to_str().unwrap(),
        "--target",
        "attention",
        "--max-kl",
        "10.0",
        "--out",
        out_mixed.to_str().unwrap(),
        "--cpu",
    ]);
    assert!(
        r_edit.status.success(),
        "mixed HF Inkling 2 wsp edit must succeed:\nstderr: {}",
        String::from_utf8_lossy(&r_edit.stderr)
    );
    let edits_path = out_mixed.join("edits.json");
    let edits_text = std::fs::read_to_string(&edits_path).unwrap();
    let doc = json::parse(&edits_text).unwrap();
    let ops = doc.get("ops").unwrap().as_array().unwrap();
    assert!(!ops.is_empty(), "expected at least one accepted op on mixed HF fixture");
    let st_name = ops[0].get("safetensors_tensor_name").unwrap().as_str().unwrap();
    assert!(
        st_name.starts_with("model.llm.layers.") && st_name.ends_with(".attn.wo_ud.weight"),
        "expected Inkling 2 HF tensor name, got {st_name:?}"
    );

    // 3. `replay_edits_json`, `W0Identity`, `save_state`/`load_state`, and `--wsp-patch` all work
    //    on mixed HF Inkling 2 (0-ULP parity; read-only header scan decoupled!).
    let mut loaded_mixed = LlamaModel::load(&mixed_dir, Device::Cpu).unwrap();
    assert!(loaded_mixed.w0_identity().is_some(), "mixed HF Inkling 2 must carry W0Identity");
    let replayed_sess = replay_edits_json(&mut loaded_mixed, Some(&mixed_dir), &edits_text).unwrap();
    assert_eq!(replayed_sess.edit_count(), ops.len());
    let mixed_state = dir.join("mixed_ink2.session.json");
    replayed_sess.save_state(&loaded_mixed, &mixed_state).unwrap();
    let replayed_logits = loaded_mixed.forward(&[1, 2, 3], &mut loaded_mixed.new_cache(), true).unwrap().to_bits().unwrap();

    let mut reloaded_mixed = LlamaModel::load(&mixed_dir, Device::Cpu).unwrap();
    let resumed_mixed = WeightEditSession::load_state(&mut reloaded_mixed, &mixed_state).unwrap();
    assert_eq!(resumed_mixed.edit_count(), ops.len());
    let resumed_logits = reloaded_mixed.forward(&[1, 2, 3], &mut reloaded_mixed.new_cache(), true).unwrap().to_bits().unwrap();
    assert_eq!(replayed_logits, resumed_logits, "mixed HF Inkling 2 load_state must match 0-ULP");

    let mut patched_mixed = LlamaModel::load(&mixed_dir, Device::Cpu).unwrap();
    let pat_rep = rustymetal::wsp::apply_wsp_patch_file(&mut patched_mixed, &mixed_dir, &mixed_state).unwrap();
    assert_eq!(pat_rep.ops_applied, ops.len());
    let patched_logits = patched_mixed.forward(&[1, 2, 3], &mut patched_mixed.new_cache(), true).unwrap().to_bits().unwrap();
    assert_eq!(replayed_logits, patched_logits, "mixed HF Inkling 2 --wsp-patch must match 0-ULP");

    // 4. `--save-checkpoint` on mixed HF `wsp edit` fails closed (exit 2) with exact pinned string.
    let bad_ckpt = dir.join("bad_ckpt");
    let r_ckpt = run_wsp(&[
        "edit",
        "--model",
        mixed_dir.to_str().unwrap(),
        "--contrastive-spans",
        spans.to_str().unwrap(),
        "--save-checkpoint",
        bad_ckpt.to_str().unwrap(),
        "--cpu",
    ]);
    assert_eq!(r_ckpt.status.code(), Some(2));
    assert!(
        String::from_utf8_lossy(&r_ckpt.stderr).contains(MIXED_HF_SAVE_CHECKPOINT_ERR),
        "got {:?}",
        String::from_utf8_lossy(&r_ckpt.stderr)
    );
    assert!(!bad_ckpt.exists());

    // 5. Dir-out `apply-edits` on mixed HF fails closed (exit 2) with exact pinned string.
    let bad_apply = dir.join("bad_apply");
    let r_apply = run_wsp(&[
        "apply-edits",
        "--model",
        mixed_dir.to_str().unwrap(),
        "--edits",
        edits_path.to_str().unwrap(),
        "--out",
        bad_apply.to_str().unwrap(),
        "--cpu",
    ]);
    assert_eq!(r_apply.status.code(), Some(2));
    assert!(
        String::from_utf8_lossy(&r_apply.stderr).contains(MIXED_HF_SAVE_CHECKPOINT_ERR),
        "got {:?}",
        String::from_utf8_lossy(&r_apply.stderr)
    );
    assert!(!bad_apply.exists());

    // 6. Direct `save_patched_safetensors` on mixed HF returns `Error::Unsupported` with exact pinned string.
    let lib_err =
        save_patched_safetensors(&mixed_dir, &bad_apply, &[], &PatchOpts::default()).unwrap_err();
    assert!(
        matches!(lib_err, Error::Unsupported(ref s) if s == MIXED_HF_SAVE_CHECKPOINT_ERR),
        "expected exact pinned Unsupported error, got {lib_err:?}"
    );

    // 7. Pure-BF16 HF Inkling 2 keeps `--save-checkpoint` working end-to-end!
    let out_pure = dir.join("out_pure");
    let pure_ckpt = dir.join("pure_ckpt");
    let r_pure = run_wsp(&[
        "edit",
        "--model",
        pure_dir.to_str().unwrap(),
        "--contrastive-spans",
        spans.to_str().unwrap(),
        "--target",
        "attention",
        "--max-kl",
        "10.0",
        "--out",
        out_pure.to_str().unwrap(),
        "--save-checkpoint",
        pure_ckpt.to_str().unwrap(),
        "--cpu",
    ]);
    assert!(
        r_pure.status.success(),
        "pure-BF16 HF Inkling 2 --save-checkpoint must succeed:\nstderr: {}",
        String::from_utf8_lossy(&r_pure.stderr)
    );
    assert!(pure_ckpt.join("model.safetensors").is_file());
}
