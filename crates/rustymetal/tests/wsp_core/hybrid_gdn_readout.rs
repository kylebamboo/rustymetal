#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Tests for `wsp-hybrid-gdn-readout`:
//! - `ColumnTarget::LinearAttnOut` / `TargetKey::LinearAttnOut(l)` on `Qwen3.5` `Mixer::Linear`
//! - Fail-closed `out_tiled.is_some()` refusal (session, replay, probe, and CoW GGUF export)
//! - CoW GGUF inverse `ssm_out` re-tiling roundtrip (`gguf_export_retiles_qwen35_ssm_out_roundtrip`)
//! - Strict freezing of all GDN decay/conv gates (`a_log`, `dt_bias`, `in_proj_b`, `beta_proj`, `conv_w`, `ssm_a`, `ssm_conv1d`)
//! - `attention_o_inputs_at` Exact `0-ULP` GPU == CPU capture on `Mixer::Linear`

use crate::tmp_path::TmpPath;
use crate::{TELEMETRY_LOCK, err_msg};
use reference::fp::{f32_to_bf16, f32_to_f16};
use rustymetal::finetune::{PatchOpts, PatchSource, save_patched_safetensors};
use rustymetal::gguf::{ArrayValue, GgmlType, Gguf, Value};
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use rustymetal::json;
use rustymetal::nn::{Config, Linear, LlamaModel, Mixer, Weights};
use rustymetal::wsp::ops::check_safe_target_name;
use rustymetal::wsp::report::{collect_patched_tensors, replay_edits_json};
use rustymetal::wsp::{
    ColumnTarget, EditOp, TargetKey, WeightEditSession, detach_mapped_float_wsp_targets,
    detach_mapped_float_wsp_targets_for, save_patched_gguf_cow,
};
use rustymetal::{Array, Device, Dtype, Error, ExecMode, MatmulImpl, safetensors};
use std::fs::File;
use std::path::Path;

const V: usize = 32;
pub(super) const D: usize = 32;
const I: usize = 48;
const H: usize = 2;
const HKV: usize = 1;
const HD: usize = 16;
const DK: usize = 8;
pub(super) const DV: usize = 8;
const KC: usize = 4;

fn next_f32(state: &mut u64, scale: f32, center: f32) -> f32 {
    *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    let u = ((*state >> 40) as f32) / ((1u64 << 24) as f32);
    center + (2.0 * u - 1.0) * scale
}

fn gen_vec(state: &mut u64, n: usize, scale: f32, center: f32) -> Vec<f32> {
    (0..n).map(|_| next_f32(state, scale, center)).collect()
}

pub(super) fn linear_out_bits(m: &LlamaModel, layer: usize) -> Vec<u32> {
    let Mixer::Linear(la) = &m.layers[layer].mixer else {
        panic!("layer {layer} is not Mixer::Linear");
    };
    let Linear::Dense { w, .. } = &la.out else {
        panic!("layer {layer} linear_attn.out_proj is not Linear::Dense");
    };
    w.to_bits().unwrap()
}

fn linear_out_is_mapped(m: &LlamaModel, layer: usize) -> bool {
    let Mixer::Linear(la) = &m.layers[layer].mixer else {
        panic!("layer {layer} is not Mixer::Linear");
    };
    let Linear::Dense { w, .. } = &la.out else {
        panic!("layer {layer} linear_attn.out_proj is not Linear::Dense");
    };
    w.is_mapped_weight()
}

fn attn_o_is_mapped(m: &LlamaModel, layer: usize) -> bool {
    let Mixer::Attention(a) = &m.layers[layer].mixer else {
        panic!("layer {layer} is not Mixer::Attention");
    };
    let Linear::Dense { w, .. } = &a.o else {
        panic!("layer {layer} self_attn.o_proj is not Linear::Dense");
    };
    w.is_mapped_weight()
}

pub(super) fn exact_logits_bits(m: &LlamaModel, toks: &[u32]) -> Vec<u32> {
    let mut cache = m.new_cache();
    m.forward(toks, &mut cache, false).unwrap().to_bits().unwrap()
}

pub(super) struct HybridSpec {
    pub(super) hk: usize,
    pub(super) hv: usize,
    tensors: Vec<(String, Vec<f32>, Vec<usize>)>,
}

pub(super) fn build_qwen35_hybrid(dir: &Path, dt: Dtype, hk: usize, hv: usize, seed: u64) -> HybridSpec {
    let conv_c = 2 * hk * DK + hv * DV;
    let cfg = format!(
        r#"{{"model_type":"qwen3_5_text","hidden_size":{D},"num_hidden_layers":2,
        "num_attention_heads":{H},"num_key_value_heads":{HKV},"head_dim":{HD},
        "intermediate_size":{I},"vocab_size":{V},"rms_norm_eps":1e-06,
        "rope_theta":10000000.0,"tie_word_embeddings":true,"partial_rotary_factor":0.5,
        "linear_num_key_heads":{hk},"linear_num_value_heads":{hv},
        "linear_key_head_dim":{DK},"linear_value_head_dim":{DV},"linear_conv_kernel_dim":{KC},
        "layer_types":["linear_attention","full_attention"]}}"#
    );
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join("config.json"), cfg).unwrap();

    let mut s = seed;
    let mut tensors = Vec::new();
    let mut arrs: Vec<(String, Array)> = Vec::new();
    let mut add = |name: String, shape: &[usize], scale: f32, center: f32, force_f32: bool| {
        let vals = gen_vec(&mut s, shape.iter().product(), scale, center);
        let target_dt = if force_f32 { Dtype::F32 } else { dt };
        let arr = Array::from_slice(&vals, shape, Device::Cpu).unwrap().astype(target_dt);
        let rounded = arr.astype(Dtype::F32).to_vec().unwrap();
        tensors.push((name.clone(), rounded, shape.to_vec()));
        arrs.push((name, arr));
    };

    add("model.embed_tokens.weight".into(), &[V, D], 0.3, 0.0, false);
    // Layer 0: Mixer::Linear (GDN)
    let lp0 = "model.layers.0";
    add(format!("{lp0}.linear_attn.in_proj_qkv.weight"), &[conv_c, D], 0.15, 0.0, false);
    add(format!("{lp0}.linear_attn.in_proj_z.weight"), &[hv * DV, D], 0.15, 0.0, false);
    add(format!("{lp0}.linear_attn.in_proj_b.weight"), &[hv, D], 0.15, 0.0, false);
    add(format!("{lp0}.linear_attn.in_proj_a.weight"), &[hv, D], 0.15, 0.0, false);
    add(format!("{lp0}.linear_attn.conv1d.weight"), &[conv_c, 1, KC], 0.15, 0.0, false);
    add(format!("{lp0}.linear_attn.dt_bias"), &[hv], 0.1, 0.0, false);
    add(format!("{lp0}.linear_attn.A_log"), &[hv], 0.2, 0.4, true);
    add(format!("{lp0}.linear_attn.norm.weight"), &[DV], 0.15, 1.0, true);
    add(format!("{lp0}.linear_attn.out_proj.weight"), &[D, hv * DV], 0.15, 0.0, false);
    add(format!("{lp0}.mlp.gate_proj.weight"), &[I, D], 0.15, 0.0, false);
    add(format!("{lp0}.mlp.up_proj.weight"), &[I, D], 0.15, 0.0, false);
    add(format!("{lp0}.mlp.down_proj.weight"), &[D, I], 0.15, 0.0, false);
    add(format!("{lp0}.input_layernorm.weight"), &[D], 0.05, 0.0, false);
    add(format!("{lp0}.post_attention_layernorm.weight"), &[D], 0.05, 0.0, false);

    // Layer 1: Mixer::Attention (full attention with output gate)
    let lp1 = "model.layers.1";
    add(format!("{lp1}.self_attn.q_proj.weight"), &[2 * H * HD, D], 0.15, 0.0, false);
    add(format!("{lp1}.self_attn.k_proj.weight"), &[HKV * HD, D], 0.15, 0.0, false);
    add(format!("{lp1}.self_attn.v_proj.weight"), &[HKV * HD, D], 0.15, 0.0, false);
    add(format!("{lp1}.self_attn.o_proj.weight"), &[D, H * HD], 0.15, 0.0, false);
    add(format!("{lp1}.self_attn.q_norm.weight"), &[HD], 0.05, 0.0, false);
    add(format!("{lp1}.self_attn.k_norm.weight"), &[HD], 0.05, 0.0, false);
    add(format!("{lp1}.mlp.gate_proj.weight"), &[I, D], 0.15, 0.0, false);
    add(format!("{lp1}.mlp.up_proj.weight"), &[I, D], 0.15, 0.0, false);
    add(format!("{lp1}.mlp.down_proj.weight"), &[D, I], 0.15, 0.0, false);
    add(format!("{lp1}.input_layernorm.weight"), &[D], 0.05, 0.0, false);
    add(format!("{lp1}.post_attention_layernorm.weight"), &[D], 0.05, 0.0, false);
    add("model.norm.weight".into(), &[D], 0.05, 0.0, false);

    let refs: Vec<(&str, &Array)> = arrs.iter().map(|(n, a)| (n.as_str(), a)).collect();
    safetensors::save(dir.join("model.safetensors"), &refs, &[("format", "pt")]).unwrap();
    HybridSpec { hk, hv, tensors }
}

fn tile_f32(v: &[f32], shape: &[usize], axis: usize, start: usize, hd: usize, hk: usize, hv: usize) -> Vec<f32> {
    if hk == hv {
        return v.to_vec();
    }
    let (rows, cols) = (shape[0], shape.get(1).copied().unwrap_or(1));
    let r = hv / hk;
    let tiled_of = |h: usize| (h % r) * hk + (h / r);
    let mut out = v.to_vec();
    if axis == 0 {
        for h in 0..hv {
            let dst_h = tiled_of(h);
            let src_lo = (start + h * hd) * cols;
            let dst_lo = (start + dst_h * hd) * cols;
            out[dst_lo..dst_lo + hd * cols].copy_from_slice(&v[src_lo..src_lo + hd * cols]);
        }
    } else {
        for row in 0..rows {
            let srow = &v[row * cols..(row + 1) * cols];
            let drow = &mut out[row * cols..(row + 1) * cols];
            for h in 0..hv {
                let dst_h = tiled_of(h);
                let src_lo = start + h * hd;
                let dst_lo = start + dst_h * hd;
                drow[dst_lo..dst_lo + hd].copy_from_slice(&srow[src_lo..src_lo + hd]);
            }
        }
    }
    out
}

fn encode_gguf_tensor(vals: &[f32], ty: GgmlType) -> Vec<u8> {
    match ty {
        GgmlType::F32 => vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
        GgmlType::BF16 => vals.iter().flat_map(|&v| f32_to_bf16(v).to_le_bytes()).collect(),
        GgmlType::F16 => vals.iter().flat_map(|&v| f32_to_f16(v).to_le_bytes()).collect(),
        GgmlType::Q8_0 => {
            assert_eq!(vals.len() % 32, 0);
            let mut out = Vec::with_capacity((vals.len() / 32) * 34);
            for blk in vals.as_chunks::<32>().0 {
                let mut amax = 0.0_f32;
                for &x in blk {
                    assert!(x.is_finite());
                    let a = x.abs();
                    if a > amax {
                        amax = a;
                    }
                }
                let d = amax / 127.0;
                let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
                out.extend_from_slice(&f32_to_f16(d).to_le_bytes());
                for &x in blk {
                    out.push((x * inv).round().clamp(-127.0, 127.0) as i8 as u8);
                }
            }
            out
        }
        other => panic!("unexpected gguf test dtype {other:?}"),
    }
}

fn hf_to_qwen35_gguf_name(hf: &str) -> String {
    if hf == "model.embed_tokens.weight" {
        return "token_embd.weight".into();
    }
    if hf == "model.norm.weight" {
        return "output_norm.weight".into();
    }
    let rest = hf.strip_prefix("model.layers.").unwrap();
    let (l, tail) = rest.split_once('.').unwrap();
    let mapped = match tail {
        "input_layernorm.weight" => "attn_norm.weight",
        "post_attention_layernorm.weight" => "post_attention_norm.weight",
        "linear_attn.in_proj_qkv.weight" => "attn_qkv.weight",
        "linear_attn.in_proj_z.weight" => "attn_gate.weight",
        "linear_attn.in_proj_b.weight" => "ssm_beta.weight",
        "linear_attn.in_proj_a.weight" => "ssm_alpha.weight",
        "linear_attn.conv1d.weight" => "ssm_conv1d.weight",
        "linear_attn.dt_bias" => "ssm_dt.bias",
        "linear_attn.A_log" => "ssm_a",
        "linear_attn.norm.weight" => "ssm_norm.weight",
        "linear_attn.out_proj.weight" => "ssm_out.weight",
        "self_attn.q_proj.weight" => "attn_q.weight",
        "self_attn.k_proj.weight" => "attn_k.weight",
        "self_attn.v_proj.weight" => "attn_v.weight",
        "self_attn.o_proj.weight" => "attn_output.weight",
        "self_attn.q_norm.weight" => "attn_q_norm.weight",
        "self_attn.k_norm.weight" => "attn_k_norm.weight",
        "mlp.gate_proj.weight" => "ffn_gate.weight",
        "mlp.up_proj.weight" => "ffn_up.weight",
        "mlp.down_proj.weight" => "ffn_down.weight",
        other => panic!("unmapped HF tensor {other}"),
    };
    format!("blk.{l}.{mapped}")
}

pub(super) fn write_qwen35_gguf_custom(
    path: &Path,
    spec: &HybridSpec,
    mat_ty: GgmlType,
    ssm_out_ty: Option<GgmlType>,
    mut mutate_md: impl FnMut(&mut Vec<(String, Value)>),
) {
    let a = "qwen35";
    let (hk, hv) = (spec.hk, spec.hv);
    let conv_c = 2 * hk * DK + hv * DV;
    let mut md: Vec<(String, Value)> = vec![
        ("general.architecture".into(), Value::String(a.into())),
        ("general.type".into(), Value::String("model".into())),
        (format!("{a}.block_count"), Value::U32(2)),
        (format!("{a}.context_length"), Value::U32(256)),
        (format!("{a}.embedding_length"), Value::U32(D as u32)),
        (format!("{a}.feed_forward_length"), Value::U32(I as u32)),
        (format!("{a}.attention.head_count"), Value::U32(H as u32)),
        (format!("{a}.attention.head_count_kv"), Value::U32(HKV as u32)),
        (format!("{a}.attention.key_length"), Value::U32(HD as u32)),
        (format!("{a}.attention.value_length"), Value::U32(HD as u32)),
        (format!("{a}.attention.layer_norm_rms_epsilon"), Value::F32(1e-6)),
        (format!("{a}.rope.freq_base"), Value::F32(1e7)),
        (format!("{a}.rope.dimension_count"), Value::U32((HD / 2) as u32)),
        (format!("{a}.ssm.conv_kernel"), Value::U32(KC as u32)),
        (format!("{a}.ssm.state_size"), Value::U32(DK as u32)),
        (format!("{a}.ssm.group_count"), Value::U32(hk as u32)),
        (format!("{a}.ssm.time_step_rank"), Value::U32(hv as u32)),
        (format!("{a}.ssm.inner_size"), Value::U32((hv * DV) as u32)),
        (format!("{a}.full_attention_interval"), Value::U32(2)),
        (
            format!("{a}.attention.recurrent_layers"),
            Value::Array(ArrayValue::Bool(vec![true, false])),
        ),
    ];
    mutate_md(&mut md);

    let mut specs = Vec::new();
    let mut payloads = Vec::new();
    for (hf_name, vals, shape) in &spec.tensors {
        let g = hf_to_qwen35_gguf_name(hf_name);
        let mut v = vals.clone();
        let mut sh = shape.clone();
        if hf_name.ends_with("norm.weight") && !hf_name.ends_with("linear_attn.norm.weight") {
            v = v.iter().map(|&x| reference::ops::add(x, 1.0)).collect();
        }
        if hf_name.ends_with("A_log") {
            v = v.iter().map(|&x| -reference::math::exp_f32(x)).collect();
        }
        if hf_name.ends_with("conv1d.weight") {
            sh = vec![conv_c, KC];
        }
        let part = g.split('.').nth(2).filter(|_| g.starts_with("blk.")).unwrap_or("");
        v = match part {
            "attn_qkv" | "ssm_conv1d" => tile_f32(&v, &sh, 0, 2 * hk * DK, DV, hk, hv),
            "attn_gate" => tile_f32(&v, &sh, 0, 0, DV, hk, hv),
            "ssm_beta" | "ssm_alpha" => tile_f32(&v, &sh, 0, 0, 1, hk, hv),
            "ssm_a" | "ssm_dt" => tile_f32(&v, &[sh[0], 1], 0, 0, 1, hk, hv),
            "ssm_out" => tile_f32(&v, &sh, 1, 0, DV, hk, hv),
            _ => v,
        };
        let ty = if part == "ssm_out" {
            ssm_out_ty.unwrap_or(mat_ty)
        } else if sh.len() == 1 || part == "ssm_conv1d" || g.ends_with("_norm.weight") {
            GgmlType::F32
        } else {
            mat_ty
        };
        let dims: Vec<usize> = sh.iter().rev().copied().collect();
        let bytes = encode_gguf_tensor(&v, ty);
        specs.push(TensorSpec { name: g, ty, dims });
        payloads.push(bytes);
    }

    let mut w = GgufWriter::new(File::create(path).unwrap(), &md, specs).unwrap();
    for bytes in &payloads {
        w.write_tensor(bytes).unwrap();
    }
    w.finish().unwrap();
}

pub(super) fn write_qwen35_gguf(path: &Path, spec: &HybridSpec, mat_ty: GgmlType, ssm_out_ty: Option<GgmlType>) {
    write_qwen35_gguf_custom(path, spec, mat_ty, ssm_out_ty, |_| {});
}

#[test]
fn gguf_export_retiles_qwen35_ssm_out_roundtrip() {
    let _g = TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let toks = [2u32, 7, 13, 21, 5];

    for (tag, dt, mat_ty, hk, hv) in [
        ("bf16-tiled-2x6", Dtype::BF16, GgmlType::BF16, 2usize, 6usize),
        ("bf16-tiled", Dtype::BF16, GgmlType::BF16, 2usize, 4usize),
        ("f32-tiled", Dtype::F32, GgmlType::F32, 2usize, 4usize),
        ("bf16-equal", Dtype::BF16, GgmlType::BF16, 2usize, 2usize),
    ] {
        let dir = TmpPath::dir("wsp-gdn-gguf", tag);
        let hf_dir = dir.join("hf");
        let spec = build_qwen35_hybrid(&hf_dir, dt, hk, hv, 0x3501);
        let base_gguf = dir.join("base.gguf");
        let out_gguf = dir.join("patched.gguf");
        write_qwen35_gguf(&base_gguf, &spec, mat_ty, None);

        let mut mg = Gguf::open(&base_gguf, Device::Gpu).unwrap().load_model().unwrap();
        let mc_base = Gguf::open(&base_gguf, Device::Cpu).unwrap().load_model().unwrap();
        let base_logits = exact_logits_bits(&mg, &toks);
        assert_eq!(base_logits, exact_logits_bits(&mc_base, &toks), "{tag}: base GPU!=CPU");

        if let Mixer::Linear(la) = &mg.layers[0].mixer {
            assert_eq!(la.out_tiled, None, "{tag}: float ssm_out must load untiled");
        }

        let w0_bits = linear_out_bits(&mg, 0);
        detach_mapped_float_wsp_targets(&mut mg).unwrap();
        assert!(!linear_out_is_mapped(&mg, 0));
        assert_eq!(linear_out_bits(&mg, 0), w0_bits, "{tag}: detach 0-ULP");

        let mut sess = WeightEditSession::new(&mg).unwrap();
        sess.snapshot();
        // Non-symmetric head edits across heads 0..hv so incorrect re-tiling immediately fails.
        let mut dir_f32 = vec![0.0_f32; D];
        dir_f32[0] = 0.6;
        dir_f32[3] = -0.8;
        sess.apply(
            &mut mg,
            &EditOp::ProjectColumns {
                layer: 0,
                target: ColumnTarget::LinearAttnOut,
                cols: vec![0, 1, DV, DV + 2],
                dir_f32,
                alpha: 0.75,
                norm_preserving: false,
            },
        )
        .unwrap();
        sess.apply(
            &mut mg,
            &EditOp::ScaleColumns {
                layer: 0,
                target: ColumnTarget::LinearAttnOut,
                cols: vec![DV - 1, (hv - 1) * DV + 1],
                scale: 0.5,
            },
        )
        .unwrap();
        let u_f64: Vec<f64> = (0..D).map(|r| if r % 2 == 0 { 0.05 } else { -0.03 }).collect();
        let v_f64 = vec![0.4_f64, -0.7];
        sess.apply(
            &mut mg,
            &EditOp::AddLowRank {
                layer: 0,
                target: ColumnTarget::LinearAttnOut,
                cols: Some(vec![2, ((hv - 1) * DV + 3) as u32]),
                rank: 1,
                u_f64,
                v_f64,
            },
        )
        .unwrap();

        let patched_w_bits = linear_out_bits(&mg, 0);
        assert_ne!(patched_w_bits, w0_bits, "{tag}: edits must mutate linear_attn.out_proj");
        let patched_logits = exact_logits_bits(&mg, &toks);
        assert_ne!(patched_logits, base_logits, "{tag}: patched forward must change");

        let summary = save_patched_gguf_cow(&base_gguf, &out_gguf, &mg, &sess).unwrap();
        assert_eq!(summary.tensors_patched, 1);
        assert_eq!(summary.bytes_written, (D * hv * DV * dt.size()) as u64);

        // When Hk < Hv, verify exact disk head permutation (and non-involutory [0,3,1,4,2,5] on (2,6)).
        if hk < hv {
            let g_out = Gguf::open(&out_gguf, Device::Cpu).unwrap();
            let disk_bits = g_out.array("blk.0.ssm_out.weight").unwrap().to_bits().unwrap();
            assert_ne!(disk_bits, patched_w_bits, "{tag}: disk GGUF ssm_out must be re-tiled");
            if (hk, hv) == (2, 6) {
                let cols = hv * DV;
                let want_disk_order = [0usize, 3, 1, 4, 2, 5];
                let wrong_inverse = [0usize, 2, 4, 1, 3, 5];
                let mut inv_differs = false;
                for row in 0..D {
                    for (disk_h, &hf_h) in want_disk_order.iter().enumerate() {
                        let d_lo = row * cols + disk_h * DV;
                        let s_lo = row * cols + hf_h * DV;
                        assert_eq!(&disk_bits[d_lo..d_lo + DV], &patched_w_bits[s_lo..s_lo + DV], "(2,6) row {row} disk head {disk_h} != HF head {hf_h}");
                        let inv_lo = row * cols + wrong_inverse[disk_h] * DV;
                        if disk_bits[d_lo..d_lo + DV] != patched_w_bits[inv_lo..inv_lo + DV] {
                            inv_differs = true;
                        }
                    }
                }
                assert!(inv_differs, "(2,6) must distinguish forward [0,3,1,4,2,5] from inverse [0,2,4,1,3,5]");
            }
        }

        // Reload on BOTH GPU & CPU and prove 0-ULP weight & Exact forward parity.
        let reloaded_gpu = Gguf::open(&out_gguf, Device::Gpu).unwrap().load_model().unwrap();
        let reloaded_cpu = Gguf::open(&out_gguf, Device::Cpu).unwrap().load_model().unwrap();
        assert_eq!(linear_out_bits(&reloaded_gpu, 0), patched_w_bits, "{tag}: reloaded GPU weights != patched");
        assert_eq!(linear_out_bits(&reloaded_cpu, 0), patched_w_bits, "{tag}: reloaded CPU weights != patched");
        let rel_gpu_logits = exact_logits_bits(&reloaded_gpu, &toks);
        let rel_cpu_logits = exact_logits_bits(&reloaded_cpu, &toks);
        assert_eq!(rel_gpu_logits, patched_logits, "{tag}: reloaded GPU logits != patched");
        assert_eq!(rel_cpu_logits, patched_logits, "{tag}: reloaded CPU logits != patched");

        // Failure case A: `save_patched_gguf_cow` refuses `out_tiled.is_some()` verbatim.
        if let Mixer::Linear(la) = &mut mg.layers[0].mixer {
            la.out_tiled = Some(hk);
        }
        let bad_out = dir.join("should-not-exist-tiled.gguf");
        let err = save_patched_gguf_cow(&base_gguf, &bad_out, &mg, &sess).unwrap_err();
        assert!(matches!(err, Error::Unsupported(_)), "got {err:?}");
        assert_eq!(
            err_msg(err),
            "save_patched_gguf_cow: GGUF ssm_out re-tiling requires un-tiled linear_attn.out_proj shape [D, Hv*Dv]"
        );
        assert!(!bad_out.exists());
        if let Mixer::Linear(la) = &mut mg.layers[0].mixer {
            la.out_tiled = None;
        }

        // Failure case B: `save_patched_gguf_cow` refuses mismatched, absent, or wrong-typed metadata.
        if (hk, hv) == (2, 6) {
            type MdMut = fn(&mut Vec<(String, Value)>);
            let mutators: [(&str, MdMut); 6] = [
                ("bad-hk", |md| { md.retain(|(k, _)| k != "qwen35.ssm.group_count"); md.push(("qwen35.ssm.group_count".into(), Value::U32(1))); }),
                ("missing-arch", |md| md.retain(|(k, _)| k != "general.architecture")),
                ("wrong-arch", |md| { md.retain(|(k, _)| k != "general.architecture"); md.push(("general.architecture".into(), Value::String("llama".into()))); }),
                ("missing-hk", |md| md.retain(|(k, _)| k != "qwen35.ssm.group_count")),
                ("float-hv", |md| { md.retain(|(k, _)| k != "qwen35.ssm.time_step_rank"); md.push(("qwen35.ssm.time_step_rank".into(), Value::F32(6.0))); }),
                ("neg-inner", |md| { md.retain(|(k, _)| k != "qwen35.ssm.inner_size"); md.push(("qwen35.ssm.inner_size".into(), Value::I32(-48))); }),
            ];
            for (case_tag, f) in mutators {
                let bad_gguf = dir.join(format!("bad-{case_tag}.gguf"));
                write_qwen35_gguf_custom(&bad_gguf, &spec, mat_ty, None, f);
                let bad_out2 = dir.join(format!("should-not-exist-{case_tag}.gguf"));
                let err2 = save_patched_gguf_cow(&bad_gguf, &bad_out2, &mg, &sess).unwrap_err();
                assert!(matches!(err2, Error::Unsupported(_)), "{case_tag}: got {err2:?}");
                assert_eq!(err_msg(err2), "save_patched_gguf_cow: GGUF ssm_out re-tiling requires un-tiled linear_attn.out_proj shape [D, Hv*Dv]");
                assert!(!bad_out2.exists(), "{case_tag}: must not create output file");
            }
        }
    }
}

#[test]
fn tiled_gguf_layout_and_decay_conv_gates_refused_verbatim() {
    let _g = TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = TmpPath::dir("wsp-gdn-tiled", "refuse");
    let hf_dir = dir.join("hf");
    let spec = build_qwen35_hybrid(&hf_dir, Dtype::BF16, 2, 4, 0x3502);

    // 1. Real Q8_0 quantized `blk.0.ssm_out.weight` sets `out_tiled = Some(2)` at GGUF load.
    let q8_gguf = dir.join("q8-ssm-out.gguf");
    write_qwen35_gguf(&q8_gguf, &spec, GgmlType::BF16, Some(GgmlType::Q8_0));
    let mut mq = Gguf::open(&q8_gguf, Device::Gpu).unwrap().load_model().unwrap();
    if let Mixer::Linear(la) = &mq.layers[0].mixer {
        assert_eq!(la.out_tiled, Some(2));
    }
    detach_mapped_float_wsp_targets(&mut mq).unwrap();
    let mut sq = WeightEditSession::new(&mq).unwrap();
    let tiled_op = EditOp::ScaleColumns {
        layer: 0,
        target: ColumnTarget::LinearAttnOut,
        cols: vec![0],
        scale: 0.5,
    };
    let err_q8 = sq.apply(&mut mq, &tiled_op).unwrap_err();
    assert!(matches!(err_q8, Error::Unsupported(_)), "got {err_q8:?}");
    assert_eq!(
        err_msg(err_q8),
        "wsp: linear_attn.out_proj on tiled GGUF layout (layer 0) is unsupported; requires untiled HF column order"
    );

    // 2. Probe `attention_o_inputs_at` refuses tiled GDN layer verbatim.
    let err_probe = mq.attention_o_inputs_at(&[1, 2, 3], &[0], None, 1).err().unwrap();
    assert!(matches!(err_probe, Error::Unsupported(_)), "got {err_probe:?}");
    assert_eq!(
        err_msg(err_probe),
        "wsp: linear_attn.out_proj on tiled GGUF layout (layer 0) is unsupported; requires untiled HF column order"
    );

    // 3. Synthetic float `gdn.out` with `out_tiled = Some(2)`: both `session.apply` and
    //    `replay_edits_json` refuse with the exact pinned `Error::Unsupported` string, 0-ULP untouched.
    let mut m_hf = LlamaModel::load(&hf_dir, Device::Gpu).unwrap();
    detach_mapped_float_wsp_targets(&mut m_hf).unwrap();
    let mut s_good = WeightEditSession::new(&m_hf).unwrap();
    s_good.apply(&mut m_hf, &tiled_op).unwrap();
    let edits_text = s_good.edits_json();

    let mut m_tiled = LlamaModel::load(&hf_dir, Device::Gpu).unwrap();
    detach_mapped_float_wsp_targets(&mut m_tiled).unwrap();
    let before_bits = linear_out_bits(&m_tiled, 0);
    if let Mixer::Linear(la) = &mut m_tiled.layers[0].mixer {
        la.out_tiled = Some(2);
    }
    let mut s_tiled = WeightEditSession::new(&m_tiled).unwrap();
    let err_apply = s_tiled.apply(&mut m_tiled, &tiled_op).unwrap_err();
    assert!(matches!(err_apply, Error::Unsupported(_)));
    assert_eq!(
        err_msg(err_apply),
        "wsp: linear_attn.out_proj on tiled GGUF layout (layer 0) is unsupported; requires untiled HF column order"
    );
    assert_eq!(linear_out_bits(&m_tiled, 0), before_bits);

    let err_replay = replay_edits_json(&mut m_tiled, Some(&hf_dir), &edits_text).err().unwrap();
    assert!(matches!(err_replay, Error::Unsupported(_)), "got {err_replay:?}");
    assert_eq!(
        err_msg(err_replay),
        "wsp: linear_attn.out_proj on tiled GGUF layout (layer 0) is unsupported; requires untiled HF column order"
    );
    assert_eq!(linear_out_bits(&m_tiled, 0), before_bits);

    // 4. Existing `AttnOut` / `ScaleAttentionHead` refusal on `Mixer::Linear` stays verbatim, and
    //    `LinearAttnOut` on `Mixer::Attention` (layer 1) is refused.
    let err_attn_on_lin = s_good
        .apply(&mut m_hf, &EditOp::ScaleColumns { layer: 0, target: ColumnTarget::AttnOut, cols: vec![0], scale: 0.5 })
        .unwrap_err();
    assert!(matches!(err_attn_on_lin, Error::Unsupported(_)));
    assert_eq!(err_msg(err_attn_on_lin), "layer 0 is Mixer::Linear (no AttnOut o_proj)");

    let err_head_on_lin = s_good
        .apply(&mut m_hf, &EditOp::ScaleAttentionHead { layer: 0, head: 0, scale: 0.5 })
        .unwrap_err();
    assert!(matches!(err_head_on_lin, Error::Unsupported(_)));
    assert_eq!(err_msg(err_head_on_lin), "layer 0 is Mixer::Linear (no AttnOut o_proj)");

    let err_lin_on_attn = s_good
        .apply(&mut m_hf, &EditOp::ScaleColumns { layer: 1, target: ColumnTarget::LinearAttnOut, cols: vec![0], scale: 0.5 })
        .unwrap_err();
    assert!(matches!(err_lin_on_attn, Error::Unsupported(_)));

    // 5. Safe-target policy allows `linear_attn.out_proj` / `ssm_out` and freezes every GDN
    //    decay/conv gate unconditionally (even when `allow_routed_experts == true`).
    for ok_name in ["model.layers.0.linear_attn.out_proj.weight", "blk.0.ssm_out.weight"] {
        check_safe_target_name(ok_name, false).unwrap();
    }
    for frozen in [
        "model.layers.0.linear_attn.A_log",
        "model.layers.0.linear_attn.a_log",
        "model.layers.0.linear_attn.dt_bias",
        "model.layers.0.linear_attn.in_proj_b.weight",
        "model.layers.0.linear_attn.in_proj_a.weight",
        "model.layers.0.linear_attn.beta_proj.weight",
        "model.layers.0.linear_attn.conv_w",
        "model.layers.0.linear_attn.conv_weight",
        "model.layers.0.linear_attn.conv1d.weight",
        "blk.0.ssm_a",
        "blk.0.ssm_dt.bias",
        "blk.0.ssm_conv1d.weight",
    ] {
        for allow_exp in [false, true] {
            let e = check_safe_target_name(frozen, allow_exp).unwrap_err();
            assert!(matches!(e, Error::Unsupported(_)), "frozen {frozen} allow_exp={allow_exp}: {e:?}");
            assert_eq!(
                err_msg(e),
                format!(
                    "wsp: target {frozen} is frozen by default safe-target policy (decay/conv, MLA/DSA, mHC, or routed expert)"
                )
            );
        }
    }
}

#[test]
fn linear_attn_out_detach_rollback_replay_session_and_safetensors_0ulp() {
    let _g = TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = TmpPath::dir("wsp-gdn-e2e", "bf16");
    let hf_dir = dir.join("hf");
    let _ = build_qwen35_hybrid(&hf_dir, Dtype::BF16, 2, 4, 0x3503);
    let toks = [1u32, 9, 14, 23];

    // 1. Mapped `linear_attn.out_proj` refused before detach; scoped detach detaches only layer 0.
    let cfg_bytes = std::fs::read(hf_dir.join("config.json")).unwrap();
    let cfg = Config::from_json(&json::parse_bytes(&cfg_bytes).unwrap()).unwrap();
    let weights_open = Weights::open_dir(&hf_dir, Device::Gpu).unwrap();
    let mut m_mapped = LlamaModel::from_weights(cfg, &weights_open, Device::Gpu).unwrap();
    drop(weights_open);
    assert!(linear_out_is_mapped(&m_mapped, 0));
    assert!(attn_o_is_mapped(&m_mapped, 1));
    let w0_bits = linear_out_bits(&m_mapped, 0);

    let mut s_mapped = WeightEditSession::new(&m_mapped).unwrap();
    let op_scale = EditOp::ScaleColumns {
        layer: 0,
        target: ColumnTarget::LinearAttnOut,
        cols: vec![0, 5, 17],
        scale: 0.75,
    };
    let err_mapped = s_mapped.apply(&mut m_mapped, &op_scale).unwrap_err();
    assert!(matches!(err_mapped, Error::Unsupported(_)));
    assert!(err_msg(err_mapped).contains("file-mapped"));
    drop(s_mapped);

    let detached = detach_mapped_float_wsp_targets_for(&mut m_mapped, Some(&[0]), true, false).unwrap();
    assert_eq!(detached, 1);
    assert!(!linear_out_is_mapped(&m_mapped, 0));
    assert!(attn_o_is_mapped(&m_mapped, 1), "scoped detach must leave layer 1 mapped");
    assert_eq!(linear_out_bits(&m_mapped, 0), w0_bits, "detach must be 0-ULP");

    // 2. `ModelFingerprint` catches replacing ONLY `gdn.out` with a bit-identical independent `Array`
    //    (all other target `NodeId`s identical), proving `gdn.out` itself is fingerprinted.
    let mut m = LlamaModel::load(&hf_dir, Device::Gpu).unwrap();
    detach_mapped_float_wsp_targets(&mut m).unwrap();
    let mut sess = WeightEditSession::new(&m).unwrap();
    let orig_gdn_out = if let Mixer::Linear(la) = &mut m.layers[0].mixer {
        let Linear::Dense { w, .. } = &mut la.out else { panic!() };
        let cp = w.try_copy().unwrap();
        rustymetal::eval(&[&cp]).unwrap();
        std::mem::replace(w, cp)
    } else {
        panic!()
    };
    let err_fp = sess.apply(&mut m, &op_scale).unwrap_err();
    assert!(matches!(err_fp, Error::InvalidArgument(_)));
    assert!(err_msg(err_fp).contains("fingerprint"));
    if let Mixer::Linear(la) = &mut m.layers[0].mixer
        && let Linear::Dense { w, .. } = &mut la.out
    {
        *w = orig_gdn_out;
    }

    // 3. `--targets routed-experts` forbids frozen trunk `LinearAttnOut`.
    sess.set_routed_experts_only(true);
    let err_routed = sess.apply(&mut m, &op_scale).unwrap_err();
    assert_eq!(err_msg(err_routed), "wsp: --targets routed-experts forbids frozen trunk target LinearAttnOut");
    sess.set_routed_experts_only(false);

    // 4. Snapshot + apply `ScaleColumns`, `AddRank1`, and full-width `AddLowRank` + `committed_keys`.
    sess.snapshot();
    sess.apply(&mut m, &op_scale).unwrap();
    let u_r1: Vec<f32> = (0..D).map(|r| ((r as f32) - 16.0) * 0.01).collect();
    sess.apply(
        &mut m,
        &EditOp::AddRank1 {
            layer: 0,
            target: ColumnTarget::LinearAttnOut,
            cols: vec![1, 9],
            u_f32: u_r1,
            v_f32: vec![0.5, -0.25],
            alpha: 1.0,
        },
    )
    .unwrap();
    let u_lr: Vec<f64> = (0..D).map(|r| ((r as f64) * 0.01) - 0.15).collect();
    let v_lr: Vec<f64> = (0..4 * DV).map(|c| if c % 3 == 0 { 0.04 } else { -0.02 }).collect();
    sess.apply(
        &mut m,
        &EditOp::AddLowRank {
            layer: 0,
            target: ColumnTarget::LinearAttnOut,
            cols: None,
            rank: 1,
            u_f64: u_lr,
            v_f64: v_lr,
        },
    )
    .unwrap();
    sess.push_committed_keys(TargetKey::LinearAttnOut(0), vec![vec![1.0; 4 * DV]]).unwrap();

    let edited_bits = linear_out_bits(&m, 0);
    assert_ne!(edited_bits, w0_bits);
    let edited_logits = exact_logits_bits(&m, &toks);

    // Verify `edits.json` schema & tensor names.
    let edits_text = sess.edits_json();
    assert!(edits_text.contains(r#""target_kind":"linear_attn_out""#));
    assert!(edits_text.contains(r#""safetensors_tensor_name":"model.layers.0.linear_attn.out_proj.weight""#));
    assert!(edits_text.contains(r#""gguf_tensor_name":"blk.0.ssm_out.weight""#));

    // Verify `collect_patched_tensors` + `save_patched_safetensors` 0-ULP reload.
    let patches = collect_patched_tensors(&m, &hf_dir, &sess).unwrap();
    assert_eq!(patches.len(), 1);
    assert_eq!(patches[0].name, "model.layers.0.linear_attn.out_proj.weight");
    assert!(matches!(patches[0].source, PatchSource::Whole(_)));
    let patched_hf = dir.join("patched-hf");
    save_patched_safetensors(&hf_dir, &patched_hf, &patches, &PatchOpts::default()).unwrap();
    drop(patches);
    let m_reloaded = LlamaModel::load(&patched_hf, Device::Gpu).unwrap();
    assert_eq!(linear_out_bits(&m_reloaded, 0), edited_bits);
    assert_eq!(exact_logits_bits(&m_reloaded, &toks), edited_logits);

    // Verify `replay_edits_json` 0-ULP parity on a fresh model.
    let mut m_replay = LlamaModel::load(&hf_dir, Device::Gpu).unwrap();
    let s_replay = replay_edits_json(&mut m_replay, Some(&hf_dir), &edits_text).unwrap();
    assert_eq!(s_replay.ops_digest(), sess.ops_digest());
    assert_eq!(linear_out_bits(&m_replay, 0), edited_bits);

    // Verify LIFO rollback restores 0-ULP W0 bits, then commit + `session.json` round-trip.
    assert!(sess.rollback(&mut m).unwrap());
    assert_eq!(linear_out_bits(&m, 0), w0_bits, "LIFO rollback must restore 0-ULP");
    assert!(sess.committed_keys(TargetKey::LinearAttnOut(0)).is_empty());

    sess.apply(&mut m, &op_scale).unwrap();
    sess.push_committed_keys(TargetKey::LinearAttnOut(0), vec![vec![0.5; 4 * DV]]).unwrap();
    let state_path = dir.join("session.json");
    sess.save_state(&m, &state_path).unwrap();
    let expected_after_scale = linear_out_bits(&m, 0);

    let mut m_resumed = LlamaModel::load(&hf_dir, Device::Gpu).unwrap();
    let s_resumed = WeightEditSession::load_state(&mut m_resumed, &state_path).unwrap();
    assert_eq!(linear_out_bits(&m_resumed, 0), expected_after_scale);
    assert_eq!(s_resumed.ops_digest(), sess.ops_digest());
    assert_eq!(s_resumed.committed_keys(TargetKey::LinearAttnOut(0)).len(), 1);
}

#[test]
fn linear_attn_o_inputs_probe_exact_0ulp_gpu_eq_cpu_and_linear_identity() {
    let _g = TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let cases: [(&[u32], &[usize]); 2] = [(&[3u32, 11, 19, 27, 4], &[1usize, 3]), (&[7u32], &[0usize])];

    for dt in [Dtype::F32, Dtype::BF16] {
        let dir = TmpPath::dir("wsp-gdn-probe", &format!("{dt:?}"));
        let _ = build_qwen35_hybrid(&dir, dt, 2, 4, 0x3504);
        let mg = LlamaModel::load(&dir, Device::Gpu).unwrap();
        let mc = LlamaModel::load(&dir, Device::Cpu).unwrap();
        let mut mf = LlamaModel::load(&dir, Device::Gpu).unwrap();
        mf.exec_mode = ExecMode::Fast;

        for (toks, pos) in cases {
            let tg = mg.attention_o_inputs_at(toks, &[0, 1], Some(pos), 1).unwrap();
            let tc = mc.attention_o_inputs_at(toks, &[0, 1], Some(pos), 2).unwrap();
            let tf = mf.attention_o_inputs_at(toks, &[0, 1], Some(pos), 1).unwrap();
            let (g0, c0, f0) = (tg[0].as_ref().unwrap(), tc[0].as_ref().unwrap(), tf[0].as_ref().unwrap());
            assert_eq!((g0.layer, g0.num_heads, g0.head_dim), (0, 4, DV));
            assert_eq!(g0.o_input.shape(), &[pos.len(), 4 * DV]);
            assert_eq!(g0.o_input.to_bits().unwrap(), c0.o_input.to_bits().unwrap(), "{dt:?} T={}: L0 GPU!=CPU", toks.len());
            assert_eq!(g0.o_input.to_bits().unwrap(), f0.o_input.to_bits().unwrap(), "{dt:?} T={}: L0 Fast!=Exact", toks.len());
            let (g1, c1) = (tg[1].as_ref().unwrap(), tc[1].as_ref().unwrap());
            assert_eq!((g1.layer, g1.num_heads, g1.head_dim), (1, H, HD));
            assert_eq!(g1.o_input.to_bits().unwrap(), c1.o_input.to_bits().unwrap(), "{dt:?} T={}: L1 GPU!=CPU", toks.len());

            // Exact identity: `o_input @ out_proj^T == GatedDeltaNet::forward(h0)` at `pos` (T=1 and T>1).
            let x0 = mg.embed.forward(toks, Device::Gpu).unwrap().try_reshape(&[1, toks.len(), D]).unwrap();
            let h0 = mg.layers[0].input_norm.forward(&x0).unwrap();
            let Mixer::Linear(la0) = &mg.layers[0].mixer else { panic!() };
            let (y_full, _) = la0.forward(&h0, None).unwrap();
            let y_from_tap = la0.out.forward_with(&g0.o_input.try_reshape(&[1, pos.len(), 4 * DV]).unwrap(), MatmulImpl::Exact).unwrap();
            for (qi, &p) in pos.iter().enumerate() {
                assert_eq!(
                    y_from_tap.try_slice(1, qi, qi + 1).unwrap().to_bits().unwrap(),
                    y_full.try_slice(1, p, p + 1).unwrap().to_bits().unwrap(),
                    "{dt:?} T={}: out_proj(tap[{qi}]) != GDN forward at pos {p}",
                    toks.len()
                );
            }
            let aw = mg.attention_weights_at(toks, &[0, 1], pos, 1).unwrap();
            assert!(aw[0].is_none() && aw[1].is_some());
        }
    }
}
