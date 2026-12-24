#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Slice A (`gemma4-cow-safetensors-export`) WSP `edits.json` (`schema_version: 2`) ->
//! `wsp apply-edits` 0-ULP replay & rollback golden suite (`approved-spec.md` §2.2, §2.3, §2.5):
//! - Freshly loaded BF16 `router.per_expert_scale` eager `eval` (`rmx-safety` S4).
//! - `-0.0`, subnormal, and custom-NaN-payload exact LIFO rollback.
//! - All 8 `EditOp` variants (incl. duplicate-expert `ScaleExpertScalarsBatch` ordering) 0-ULP
//!   replay across 2-shard BF16 Gemma 4 + byte-verbatim untouched tensors.
//! - Pinned `edits.json` v1 and malformed `ops[]` refusal strings.
//! - 2-D per-expert `FeedForward::Moe` (`TargetKey::MoeDown` -> `PatchSource::Slice`) 0-ULP replay.

#[allow(unused_imports)]
pub(crate) use crate::gemma4_safetensors as g4st;
#[allow(unused_imports)]
pub(crate) use crate::tmp_path;

use rustymetal::finetune::PatchSource;
use rustymetal::nn::LlamaModel;
use rustymetal::safetensors::SafeTensors;
use rustymetal::wsp::report::{
    MoeTensorLayout, collect_patched_tensors, parse_edits_json_v2, replay_edits_json,
};
use rustymetal::wsp::{ColumnTarget, EditOp, ExpertTarget, TargetKey, WeightEditSession};
use rustymetal::{Array, Device, Dtype, Error, safetensors};
use std::path::Path;
use std::process::Command;
use tmp_path::TmpPath;

struct MapGuard(bool);
impl Drop for MapGuard {
    fn drop(&mut self) {
        rustymetal::set_map_weight_files(self.0);
    }
}

fn write_two_shard_from_tensors(dir: &Path, all: &[(String, Array)]) {
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join("config.json"), g4st::config_json()).unwrap();
    let l0_pref = format!("{}layers.0.", g4st::PREFIX);
    let emb_pref = format!("{}embed_tokens", g4st::PREFIX);
    let in_s1 = |n: &str| n.starts_with(&emb_pref) || n.starts_with(&l0_pref);
    let s1: Vec<(String, Array)> = all.iter().filter(|(n, _)| in_s1(n)).cloned().collect();
    let s2: Vec<(String, Array)> = all.iter().filter(|(n, _)| !in_s1(n)).cloned().collect();
    let (f1, f2) = ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors");
    let r1: Vec<(&str, &Array)> = s1.iter().map(|(n, a)| (n.as_str(), a)).collect();
    let r2: Vec<(&str, &Array)> = s2.iter().map(|(n, a)| (n.as_str(), a)).collect();
    safetensors::save(dir.join(f1), &r1, &[("format", "pt")]).unwrap();
    safetensors::save(dir.join(f2), &r2, &[("format", "pt")]).unwrap();
    let mut wm: Vec<String> = s1.iter().map(|(n, _)| format!("\"{n}\":\"{f1}\"")).collect();
    wm.extend(s2.iter().map(|(n, _)| format!("\"{n}\":\"{f2}\"")));
    let total_sz: usize = all.iter().map(|(_, a)| a.size() * a.dtype().size()).sum();
    std::fs::write(
        dir.join("model.safetensors.index.json"),
        format!("{{\"metadata\":{{\"total_size\":{total_sz}}},\"weight_map\":{{{}}}}}", wm.join(",")),
    )
    .unwrap();
}

fn g4_l0_scale(m: &LlamaModel) -> &Array {
    m.gemma4.as_ref().unwrap().layers[0].moe.as_ref().unwrap().down_exps_scale.as_ref().unwrap()
}

fn write_two_shard_fixture(dir: &Path) {
    g4st::write_checkpoint(dir);
    let idx_path = dir.join("model.safetensors.index.json");
    let raw = std::fs::read_to_string(&idx_path).unwrap();
    let updated = raw.replacen(
        r#"{"metadata":{"total_size":"#,
        r#"{"metadata":{"total_parameters":26544,"total_size":"#,
        1,
    );
    assert_ne!(raw, updated);
    std::fs::write(&idx_path, updated).unwrap();
    std::fs::write(dir.join("processor_config.json"), r#"{"image_size":224}"#).unwrap();
}

#[test]
fn edits_json_v2_golden_0_ulp_replay_all_ops_eager_bf16_scale_and_special_rollback() {
    let _serial = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let work = TmpPath::dir("wsp-replay-golden", "work");

    // 1. Verify `rmx-safety` S4: a Gemma 4 checkpoint whose `router.per_expert_scale` is stored on
    //    disk as `BF16` eagerly evaluates `down_exps_scale` on `LlamaModel::load` so immediate
    //    `ScaleExpertScalar` (before any forward pass!) succeeds without `State::Pending` refusal.
    let bf16_scale_dir = work.join("g4_bf16_scale");
    let mut ts_bf16_scale = g4st::tensors();
    for (name, arr) in &mut ts_bf16_scale {
        if name.ends_with(".router.per_expert_scale") {
            *arr = arr.try_astype(Dtype::BF16).unwrap();
        }
    }
    g4st::write_single(&bf16_scale_dir, &g4st::config_json(), &ts_bf16_scale);
    let mut m_bf16_s = LlamaModel::load(&bf16_scale_dir, Device::Gpu).unwrap();
    let mut s_bf16 = WeightEditSession::new(&m_bf16_s).unwrap();
    s_bf16.snapshot();
    s_bf16
        .apply(&mut m_bf16_s, &EditOp::ScaleExpertScalar { layer: 0, expert: 1, scale: 0.5 })
        .expect("freshly loaded BF16 per_expert_scale must be State::Ready for ScaleExpertScalar");
    assert!(s_bf16.rollback(&mut m_bf16_s).unwrap());

    // 2. Special-value (`-0.0`, subnormal, custom NaN payload) LIFO rollback exactness on 2-shard
    //    BF16 Gemma 4 checkpoint.
    let src_dir = work.join("g4_src");
    let mut all = g4st::tensors();
    let raw_scale_u32: [u32; 4] = [
        (-0.0_f32).to_bits(),
        0x0000_0001,
        0x7fc0_1234,
        1.25_f32.to_bits(),
    ];
    for (name, arr) in &mut all {
        if name == &format!("{}layers.0.router.per_expert_scale", g4st::PREFIX) {
            let f_vals: Vec<f32> = raw_scale_u32.iter().map(|&b| f32::from_bits(b)).collect();
            *arr = Array::from_slice(&f_vals, &[4], Device::Cpu).unwrap();
        } else if name == &format!("{}layers.0.mlp.down_proj.weight", g4st::PREFIX) {
            let mut bits16: Vec<u16> =
                arr.to_bits().unwrap().into_iter().map(|b| b as u16).collect();
            bits16[0] = 0x8000; // BF16 -0.0 in col 0, row 0
            bits16[1] = 0x7fc5; // BF16 custom NaN payload in col 1, row 0
            bits16[2] = 0x0001; // BF16 subnormal in col 2, row 0
            *arr = Array::from_bits16(&bits16, arr.shape(), Dtype::BF16, Device::Cpu).unwrap();
        }
    }
    write_two_shard_from_tensors(&src_dir, &all);

    let mut model = LlamaModel::load(&src_dir, Device::Gpu).unwrap();
    let orig_scale_bits = g4_l0_scale(&model).to_bits().unwrap();
    assert_eq!(orig_scale_bits[0], (-0.0_f32).to_bits());
    assert_eq!(orig_scale_bits[1], 0x0000_0001);
    assert_eq!(orig_scale_bits[2], 0x7fc0_1234);
    let orig_down_bits = match &model.layers[0].mlp {
        rustymetal::nn::FeedForward::Dense(m) => match &m.down {
            rustymetal::nn::Linear::Dense { w, .. } => w.to_bits().unwrap(),
            _ => unreachable!(),
        },
        _ => unreachable!(),
    };
    assert_eq!((orig_down_bits[0], orig_down_bits[1], orig_down_bits[2]), (0x8000, 0x7fc5, 0x0001));

    rustymetal::wsp::detach_mapped_float_wsp_targets(&mut model).unwrap();
    let mut session = WeightEditSession::new(&model).unwrap();
    session.snapshot();
    session
        .apply(
            &mut model,
            &EditOp::ScaleColumns {
                layer: 0,
                target: ColumnTarget::DenseMlp,
                cols: vec![0, 1, 2],
                scale: 0.0,
            },
        )
        .unwrap();
    session
        .apply(
            &mut model,
            &EditOp::ScaleExpertScalarsBatch {
                layer: 0,
                multipliers: vec![(0, 0.0), (1, 2.0), (2, 0.0)],
            },
        )
        .unwrap();
    assert!(session.rollback(&mut model).unwrap());
    let rb_scale_bits = g4_l0_scale(&model).to_bits().unwrap();
    assert_eq!(
        rb_scale_bits, orig_scale_bits,
        "rollback lost -0.0 / subnormal / NaN payload in down_exps_scale"
    );
    let rb_down_bits = match &model.layers[0].mlp {
        rustymetal::nn::FeedForward::Dense(m) => match &m.down {
            rustymetal::nn::Linear::Dense { w, .. } => w.to_bits().unwrap(),
            _ => unreachable!(),
        },
        _ => unreachable!(),
    };
    assert_eq!(
        rb_down_bits, orig_down_bits,
        "rollback lost -0.0 / subnormal / NaN payload in BF16 columns"
    );

    // 3. Clean finite checkpoint for full 8-op replay + forward logits 0-ULP comparison.
    let clean_src = work.join("g4_clean");
    write_two_shard_fixture(&clean_src);
    let mut m_live = LlamaModel::load(&clean_src, Device::Gpu).unwrap();
    rustymetal::wsp::detach_mapped_float_wsp_targets(&mut m_live).unwrap();
    let mut s_live = WeightEditSession::new(&m_live).unwrap();
    s_live.set_allow_routed_experts(true);

    // Include `-0.0` and subnormals inside `dir_f32` to verify `u32` bit encoding beats JSON float drift.
    let mut dir: Vec<f32> = (0..g4st::D).map(|i| 0.1 * ((i as f32) - 8.0)).collect();
    dir[0] = -0.0_f32;
    dir[1] = f32::from_bits(0x0000_0042);
    let u_vec: Vec<f32> = (0..g4st::D).map(|i| 0.05 * ((i % 5) as f32 - 2.0)).collect();
    let r1_err = s_live.apply(&mut m_live, &EditOp::AddRank1 {
        layer: 1, target: ColumnTarget::DenseMlp, cols: vec![2, 6], u_f32: u_vec, v_f32: vec![0.3, -0.4], alpha: 0.75,
    }).unwrap_err();
    assert!(matches!(r1_err, Error::Unsupported(ref m) if m == "EditOp::AddRank1 is not supported on post-normed Gemma 4 models"));

    let ops_to_apply = vec![
        EditOp::ProjectColumns {
            layer: 0,
            target: ColumnTarget::DenseMlp,
            cols: vec![1, 4, 9],
            dir_f32: dir.clone(),
            alpha: 1.15,
            norm_preserving: true,
        },
        EditOp::ScaleColumns {
            layer: 0,
            target: ColumnTarget::AttnOut,
            cols: vec![0, 7],
            scale: 0.625,
        },
        EditOp::ScaleAttentionHead {
            layer: 1,
            head: 2,
            scale: 0.5,
        },
        EditOp::ProjectExpertColumns {
            layer: 0,
            target: ExpertTarget::Gemma4MoeDown,
            expert: 1,
            cols: vec![0, 3, 5],
            dir_f32: dir,
            alpha: 0.9,
            norm_preserving: false,
        },
        EditOp::ScaleExpertColumns {
            layer: 0,
            target: ExpertTarget::Gemma4MoeDown,
            expert: 3,
            cols: vec![2, 4],
            scale: 0.375,
        },
        EditOp::ScaleExpertScalar {
            layer: 1,
            expert: 0,
            scale: 0.8,
        },
        // Duplicate expert 2 in non-monotonic order (`0.5` then `0.75`) + `1.0` raw-bit no-op on expert 1!
        EditOp::ScaleExpertScalarsBatch {
            layer: 0,
            multipliers: vec![(2, 0.5), (1, 1.0), (0, 1.25), (2, 0.75)],
        },
    ];
    for op in &ops_to_apply {
        s_live.apply(&mut m_live, op).unwrap();
    }

    assert_eq!(
        TargetKey::Gemma4MoeDown(0, 1).hf_tensor_name(g4st::PREFIX, MoeTensorLayout::FusedV5),
        "model.language_model.layers.0.experts.down_proj"
    );
    assert_eq!(
        TargetKey::Gemma4DownExpsScale(0).hf_tensor_name(g4st::PREFIX, MoeTensorLayout::FusedV5),
        "model.language_model.layers.0.router.per_expert_scale"
    );
    assert_eq!(
        TargetKey::MoeDown(0, 2).hf_tensor_name("model.", MoeTensorLayout::PerExpert),
        "model.layers.0.mlp.experts.2.down_proj.weight"
    );

    let edits_str = s_live.edits_json();
    let edits_path = work.join("edits_v2.json");
    std::fs::write(&edits_path, &edits_str).unwrap();

    // Default `wsp apply-edits` / `replay_edits_json` enforces safe-target policy (refuses Gemma4MoeDown).
    let replay_out = work.join("g4_replayed");
    let cli_refused = Command::new(env!("CARGO_BIN_EXE_rustymetal"))
        .args(["wsp", "apply-edits", "--model", clean_src.to_str().unwrap(), "--edits", edits_path.to_str().unwrap(), "--out", replay_out.to_str().unwrap(), "--low-mem"])
        .output()
        .unwrap();
    assert!(!cli_refused.status.success(), "default apply-edits must refuse routed experts");
    assert!(String::from_utf8_lossy(&cli_refused.stderr).contains("frozen by default safe-target policy"));

    // Explicit opt-in replay reproduces all 7 ops (incl. Gemma4MoeDown) at 0-ULP GPU/CPU & shards.
    let mut m_rep = LlamaModel::load(&clean_src, Device::Cpu).unwrap();
    let s_rep = WeightEditSession::replay_edits_json_with_routed_experts(&mut m_rep, Some(&clean_src), &edits_str, true).unwrap();
    let rep_patches = collect_patched_tensors(&m_rep, &clean_src, &s_rep).unwrap();
    let rep_dh = rustymetal::sha256::format_hex(&s_rep.ops_digest());
    rustymetal::finetune::save_patched_safetensors_with_metadata(
        &clean_src, &replay_out, &rep_patches, &rustymetal::finetune::PatchOpts::default(),
        &[(rustymetal::wsp::WSP_EXPORT_METADATA_KEY, rep_dh.as_str())],
    ).unwrap();

    let m_reloaded_gpu = LlamaModel::load(&replay_out, Device::Gpu).unwrap();
    let m_reloaded_cpu = LlamaModel::load(&replay_out, Device::Cpu).unwrap();
    let live_logits = m_live
        .logits_from_hidden(&m_live.hidden_states(&g4st::TOKENS).unwrap())
        .unwrap()
        .to_bits()
        .unwrap();
    let rel_gpu_logits = m_reloaded_gpu
        .logits_from_hidden(&m_reloaded_gpu.hidden_states(&g4st::TOKENS).unwrap())
        .unwrap()
        .to_bits()
        .unwrap();
    let rel_cpu_logits = m_reloaded_cpu
        .logits_from_hidden(&m_reloaded_cpu.hidden_states(&g4st::TOKENS).unwrap())
        .unwrap()
        .to_bits()
        .unwrap();
    assert_eq!(rel_gpu_logits, live_logits, "replayed GPU logits != in-memory live logits");
    assert_eq!(rel_cpu_logits, live_logits, "replayed CPU logits != in-memory live logits");

    let live_patches = collect_patched_tensors(&m_live, &clean_src, &s_live).unwrap();
    let touched_names: std::collections::HashSet<&str> =
        live_patches.iter().map(|p| p.name.as_str()).collect();
    let want_patch_digest = rustymetal::sha256::format_hex(&s_live.ops_digest());
    for shard in ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"] {
        let st_base = SafeTensors::open(clean_src.join(shard), Device::Cpu).unwrap();
        let st_rep = SafeTensors::open(replay_out.join(shard), Device::Cpu).unwrap();
        let mut want_meta = st_base.metadata().to_vec();
        if st_base.names().any(|n| touched_names.contains(n)) {
            want_meta.push((rustymetal::wsp::WSP_EXPORT_METADATA_KEY.into(), want_patch_digest.clone()));
        }
        assert_eq!(st_rep.metadata(), want_meta.as_slice());
        let base_names: Vec<&str> = st_base.names().collect();
        let rep_names: Vec<&str> = st_rep.names().collect();
        assert_eq!(base_names, rep_names, "shard {shard} tensor order changed");
        for name in base_names {
            if touched_names.contains(name) {
                let p = live_patches.iter().find(|p| p.name == name).unwrap();
                let want_arr = match &p.source {
                    PatchSource::Whole(a) => a.clone(),
                    PatchSource::Slice { .. } => unreachable!("Gemma 4 uses Whole tensors"),
                };
                assert_eq!(
                    st_rep.get(name).unwrap().to_bits().unwrap(),
                    want_arr.to_bits().unwrap(),
                    "touched tensor {name} in {shard} != 0-ULP in-memory bits"
                );
            } else {
                assert_eq!(
                    st_rep.raw_bytes(name).unwrap(),
                    st_base.raw_bytes(name).unwrap(),
                    "untouched tensor {name} in {shard} not byte-verbatim"
                );
            }
        }
    }

    // 4. Verify `edits.json` v1 and malformed `ops[]` pinned refusal strings.
    let v1_err = parse_edits_json_v2(r#"{"schema_version":1,"targets":[]}"#).unwrap_err();
    match v1_err {
        Error::Unsupported(msg) => assert_eq!(
            msg,
            "edits.json schema_version 1 has no ordered ops log; re-export with schema_version 2"
        ),
        other => panic!("expected Unsupported, got {other:?}"),
    }
    let unk_err =
        parse_edits_json_v2(r#"{"schema_version":2,"ops":[{"op_kind":"bogus_op"}]}"#).unwrap_err();
    match unk_err {
        Error::InvalidArgument(msg) => {
            assert_eq!(msg, r#"edits.json ops[0]: unknown op_kind "bogus_op""#);
        }
        other => panic!("expected InvalidArgument, got {other:?}"),
    }
    let miss_err = parse_edits_json_v2(
        r#"{"schema_version":2,"ops":[{"op_kind":"scale_expert_scalar","layer":0,"expert":1}]}"#,
    )
    .unwrap_err();
    match miss_err {
        Error::InvalidArgument(msg) => {
            assert_eq!(msg, "edits.json ops[0]: missing field scale_bits");
        }
        other => panic!("expected InvalidArgument, got {other:?}"),
    }
    let mut m_chk = LlamaModel::load(&clean_src, Device::Cpu).unwrap();
    let nf_res = replay_edits_json(
        &mut m_chk,
        Some(&clean_src),
        r#"{"schema_version":2,"ops":[{"op_kind":"scale_columns","layer":99,"target_kind":"dense_mlp","gguf_tensor_name":"blk.99.ffn_down.weight","cols":[0],"scale_bits":1056964608}]}"#,
    );
    match nf_res {
        Err(Error::InvalidArgument(msg)) => {
            assert_eq!(msg, "edits.json ops[0]: target blk.99.ffn_down.weight not found in model");
        }
        Err(other) => panic!("expected InvalidArgument, got {other:?}"),
        Ok(_) => panic!("expected replay_edits_json to fail on missing layer 99"),
    }

    // 5. Verify 2-D per-expert `FeedForward::Moe` (`TargetKey::MoeDown` -> `PatchSource::Slice`)
    //    `edits.json` v2 replay + `save_patched_safetensors` 0-ULP round-trip (`--copy-shards --cpu`).
    let moe_src = work.join("moe_2d_src");
    std::fs::create_dir_all(&moe_src).unwrap();
    let (mv, md, mh, mhkv, mhd, mie) = (32usize, 32usize, 4usize, 2usize, 8usize, 16usize);
    std::fs::write(
        moe_src.join("config.json"),
        format!(
            r#"{{"model_type":"qwen3_moe","hidden_size":{md},"num_hidden_layers":1,"num_attention_heads":{mh},
            "num_key_value_heads":{mhkv},"head_dim":{mhd},"intermediate_size":{mie},"moe_intermediate_size":{mie},
            "num_experts":2,"num_experts_per_tok":1,"vocab_size":{mv},"rms_norm_eps":1e-06,
            "rope_theta":1000000.0,"tie_word_embeddings":true}}"#
        ),
    )
    .unwrap();
    let mut moe_arrs: Vec<(String, Array)> = Vec::new();
    let mut mk_moe = |n: String, sh: &[usize], seed: usize| {
        let len: usize = sh.iter().product();
        let vals: Vec<f32> = (0..len)
            .map(|i| (((i + seed * 17) % 23) as f32 - 11.0) * 0.03)
            .collect();
        moe_arrs.push((
            n,
            Array::from_slice(&vals, sh, Device::Cpu).unwrap().try_astype(Dtype::BF16).unwrap(),
        ));
    };
    mk_moe("model.embed_tokens.weight".into(), &[mv, md], 1);
    mk_moe("model.layers.0.input_layernorm.weight".into(), &[md], 2);
    mk_moe("model.layers.0.self_attn.q_proj.weight".into(), &[mh * mhd, md], 3);
    mk_moe("model.layers.0.self_attn.k_proj.weight".into(), &[mhkv * mhd, md], 4);
    mk_moe("model.layers.0.self_attn.v_proj.weight".into(), &[mhkv * mhd, md], 5);
    mk_moe("model.layers.0.self_attn.o_proj.weight".into(), &[md, mh * mhd], 6);
    mk_moe("model.layers.0.self_attn.q_norm.weight".into(), &[mhd], 7);
    mk_moe("model.layers.0.self_attn.k_norm.weight".into(), &[mhd], 8);
    mk_moe("model.layers.0.post_attention_layernorm.weight".into(), &[md], 9);
    mk_moe("model.layers.0.mlp.gate.weight".into(), &[2, md], 10);
    for e in 0..2 {
        mk_moe(format!("model.layers.0.mlp.experts.{e}.gate_proj.weight"), &[mie, md], 11 + e * 3);
        mk_moe(format!("model.layers.0.mlp.experts.{e}.up_proj.weight"), &[mie, md], 12 + e * 3);
        mk_moe(format!("model.layers.0.mlp.experts.{e}.down_proj.weight"), &[md, mie], 13 + e * 3);
    }
    mk_moe("model.norm.weight".into(), &[md], 20);
    let moe_refs: Vec<(&str, &Array)> = moe_arrs.iter().map(|(n, a)| (n.as_str(), a)).collect();
    safetensors::save(moe_src.join("model.safetensors"), &moe_refs, &[("format", "pt")]).unwrap();

    let mut m_moe = LlamaModel::load(&moe_src, Device::Gpu).unwrap();
    rustymetal::wsp::detach_mapped_float_wsp_targets(&mut m_moe).unwrap();
    let mut s_moe = WeightEditSession::new(&m_moe).unwrap();
    s_moe.set_allow_routed_experts(true);
    let moe_dir_v: Vec<f32> = (0..md).map(|i| 0.1 * (i as f32 + 1.0)).collect();
    s_moe
        .apply(
            &mut m_moe,
            &EditOp::ProjectExpertColumns {
                layer: 0,
                target: ExpertTarget::MoeDown,
                expert: 1,
                cols: vec![0, 3, 7],
                dir_f32: moe_dir_v,
                alpha: 1.5,
                norm_preserving: true,
            },
        )
        .unwrap();
    let moe_edits_str = s_moe.edits_json();
    let moe_out = work.join("moe_2d_out");
    let mut m_moe_rep = LlamaModel::load(&moe_src, Device::Cpu).unwrap();
    assert!(matches!(replay_edits_json(&mut m_moe_rep, Some(&moe_src), &moe_edits_str), Err(Error::Unsupported(_))));
    let s_moe_rep = WeightEditSession::replay_edits_json_with_routed_experts(&mut m_moe_rep, Some(&moe_src), &moe_edits_str, true).unwrap();
    let moe_patches = collect_patched_tensors(&m_moe_rep, &moe_src, &s_moe_rep).unwrap();
    rustymetal::finetune::save_patched_safetensors(&moe_src, &moe_out, &moe_patches, &rustymetal::finetune::PatchOpts { copy_shards: true }).unwrap();
    let m_moe_rel = LlamaModel::load(&moe_out, Device::Gpu).unwrap();
    let m_toks = [1u32, 5, 9, 12];
    assert_eq!(
        m_moe.forward(&m_toks, &mut m_moe.new_cache(), false).unwrap().to_bits().unwrap(),
        m_moe_rel.forward(&m_toks, &mut m_moe_rel.new_cache(), false).unwrap().to_bits().unwrap()
    );
    let st_moe_base = SafeTensors::open(moe_src.join("model.safetensors"), Device::Cpu).unwrap();
    let st_moe_out = SafeTensors::open(moe_out.join("model.safetensors"), Device::Cpu).unwrap();
    assert_eq!(
        st_moe_out.raw_bytes("model.layers.0.mlp.experts.0.down_proj.weight").unwrap(),
        st_moe_base.raw_bytes("model.layers.0.mlp.experts.0.down_proj.weight").unwrap()
    );

    // 6. Verify `--no-mmap` fused-v5 MoE (`mlp.experts.{gate_up_proj,down_proj}`) `edits.json` v2
    //    replay + `collect_patched_tensors` + `save_patched_safetensors` 0-ULP round-trip, and
    //    multi-op `replay_edits_json` failure atomicity (`ops[0]` valid, `ops[1]` invalid).
    let v5_src = work.join("moe_v5_src");
    std::fs::create_dir_all(&v5_src).unwrap();
    std::fs::write(
        v5_src.join("config.json"),
        std::fs::read(moe_src.join("config.json")).unwrap(),
    )
    .unwrap();
    let mut v5_arrs: Vec<(String, Array)> = moe_arrs
        .into_iter()
        .filter(|(n, _)| !n.contains(".mlp.experts."))
        .collect();
    let mk_3d = |sh: &[usize], seed: usize| -> Array {
        let len: usize = sh.iter().product();
        let vals: Vec<f32> = (0..len)
            .map(|i| (((i + seed * 19) % 23) as f32 - 11.0) * 0.03)
            .collect();
        Array::from_slice(&vals, sh, Device::Cpu).unwrap().try_astype(Dtype::BF16).unwrap()
    };
    v5_arrs.push(("model.layers.0.mlp.experts.gate_up_proj".into(), mk_3d(&[2, 2 * mie, md], 30)));
    v5_arrs.push(("model.layers.0.mlp.experts.down_proj".into(), mk_3d(&[2, md, mie], 31)));
    let v5_refs: Vec<(&str, &Array)> = v5_arrs.iter().map(|(n, a)| (n.as_str(), a)).collect();
    safetensors::save(v5_src.join("model.safetensors"), &v5_refs, &[("format", "pt")]).unwrap();

    let _mg = MapGuard(rustymetal::map_weight_files());
    rustymetal::set_map_weight_files(false);

    let mut m_v5_live = LlamaModel::load(&v5_src, Device::Cpu).unwrap();
    let mut s_v5_live = WeightEditSession::new(&m_v5_live).unwrap();
    assert_eq!(s_v5_live.moe_layout(), MoeTensorLayout::FusedV5);
    s_v5_live.set_allow_routed_experts(true);
    s_v5_live
        .apply(
            &mut m_v5_live,
            &EditOp::ScaleExpertColumns {
                layer: 0,
                target: ExpertTarget::MoeDown,
                expert: 1,
                cols: vec![1, 5],
                scale: 0.25,
            },
        )
        .unwrap();
    let v5_edits_json = s_v5_live.edits_json();

    let mut m_v5_rep = LlamaModel::load(&v5_src, Device::Cpu).unwrap();
    let s_v5_rep = WeightEditSession::replay_edits_json_with_routed_experts(&mut m_v5_rep, Some(&v5_src), &v5_edits_json, true).unwrap();
    let v5_patches = collect_patched_tensors(&m_v5_rep, &v5_src, &s_v5_rep).unwrap();
    let v5_out = work.join("moe_v5_out");
    rustymetal::finetune::save_patched_safetensors(
        &v5_src,
        &v5_out,
        &v5_patches,
        &rustymetal::finetune::PatchOpts::default(),
    )
    .unwrap();
    let m_v5_rel = LlamaModel::load(&v5_out, Device::Cpu).unwrap();
    assert_eq!(
        m_v5_live.forward(&m_toks, &mut m_v5_live.new_cache(), false).unwrap().to_bits().unwrap(),
        m_v5_rel.forward(&m_toks, &mut m_v5_rel.new_cache(), false).unwrap().to_bits().unwrap()
    );
    drop(_mg);

    // Multi-op `replay_edits_json` atomicity: `ops[0]` is a valid destructive `scale = 0.0`, while
    // `ops[1]` fails either target precheck (`layer: 99`) or mid-apply column bounds (`cols: [9999]`).
    let mut m_atom = LlamaModel::load(&clean_src, Device::Cpu).unwrap();
    let atom_before = m_atom.logits_from_hidden(&m_atom.hidden_states(&g4st::TOKENS).unwrap()).unwrap().to_bits().unwrap();
    for (bad_second_op, expected_sub) in [
        (r#"{"op_kind":"scale_columns","layer":99,"target_kind":"dense_mlp","gguf_tensor_name":"blk.99.ffn_down.weight","cols":[0],"scale_bits":0}"#, "target blk.99.ffn_down.weight not found in model"),
        (r#"{"op_kind":"scale_columns","layer":0,"target_kind":"dense_mlp","gguf_tensor_name":"blk.0.ffn_down.weight","cols":[9999],"scale_bits":0}"#, "column 9999 out of range"),
    ] {
        let two_op_json = format!(
            r#"{{"schema_version":2,"ops":[{{"op_kind":"scale_columns","layer":0,"target_kind":"dense_mlp","gguf_tensor_name":"blk.0.ffn_down.weight","cols":[0,1,2],"scale_bits":0}},{bad_second_op}]}}"#
        );
        let Err(err) = replay_edits_json(&mut m_atom, Some(&clean_src), &two_op_json) else { panic!("expected InvalidArgument containing {expected_sub:?}, got Ok") };
        assert!(matches!(err, Error::InvalidArgument(ref m) if m.contains(expected_sub)), "expected InvalidArgument containing {expected_sub:?}, got {err:?}");
        let atom_after = m_atom.logits_from_hidden(&m_atom.hidden_states(&g4st::TOKENS).unwrap()).unwrap().to_bits().unwrap();
        assert_eq!(atom_after, atom_before, "failed multi-op replay_edits_json mutated model");
    }
}

#[test]
fn gemma4_scalar_export_narrows_bf16_and_f16_gpu_cpu_no_mmap_0_ulp() {
    use rustymetal::finetune::PatchOpts;
    let _serial = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());

    let work = TmpPath::dir("wsp-bf16-f16-scalar-export", "work");
    let scale_l0 = format!("{}layers.0.router.per_expert_scale", g4st::PREFIX);

    for (tag, dt, indexed, tie_even_mul, tie_odd_mul) in [
        ("bf16", Dtype::BF16, true, f32::from_bits(0x3f80_8000), f32::from_bits(0x3f81_8000)),
        ("f16", Dtype::F16, false, f32::from_bits(0x3f80_1000), f32::from_bits(0x3f80_3000)),
    ] {
        let src_dir = work.join(format!("{tag}_src"));
        let disk_scale = Array::from_slice(&[1.0_f32, 1.0, 1.125, 0.875], &[4], Device::Cpu)
            .unwrap()
            .try_astype(dt)
            .unwrap();
        let mut ts = g4st::tensors();
        for (n, a) in &mut ts {
            if n.ends_with(".router.per_expert_scale") {
                *a = disk_scale.clone();
            }
        }
        if indexed {
            write_two_shard_from_tensors(&src_dir, &ts);
        } else {
            g4st::write_single(&src_dir, &g4st::config_json(), &ts);
        }

        // Apply BOTH ScaleExpertScalar (Case B-scalar `0x3f70_0000`) and ScaleExpertScalarsBatch
        // (including exact IEEE-754 RNE tie-to-even and tie-from-odd multipliers + duplicate expert).
        let mut m_author = LlamaModel::load(&src_dir, Device::Gpu).unwrap();
        rustymetal::wsp::detach_mapped_float_wsp_targets(&mut m_author).unwrap();
        let mut s_author = WeightEditSession::new(&m_author).unwrap();
        let op_single =
            EditOp::ScaleExpertScalar { layer: 0, expert: 2, scale: f32::from_bits(0x3f70_0000) };
        let op_batch = EditOp::ScaleExpertScalarsBatch {
            layer: 0,
            multipliers: vec![(0, tie_even_mul), (1, tie_odd_mul), (3, 0.8_f32), (3, 1.15_f32)],
        };
        s_author.apply(&mut m_author, &op_single).unwrap();
        s_author.apply(&mut m_author, &op_batch).unwrap();

        let post_f32 = g4_l0_scale(&m_author).to_vec().unwrap();
        let post_f32_bits: Vec<u32> = post_f32.iter().map(|v| v.to_bits()).collect();
        let round_fn: fn(f32) -> u16 =
            if dt == Dtype::BF16 { reference::fp::f32_to_bf16 } else { reference::fp::f32_to_f16 };
        let widen_fn: fn(u16) -> f32 =
            if dt == Dtype::BF16 { reference::fp::bf16_to_f32 } else { reference::fp::f16_to_f32 };
        let expected_u16: Vec<u16> = post_f32.iter().copied().map(round_fn).collect();
        let expected_bytes: Vec<u8> = expected_u16.iter().flat_map(|u| u.to_le_bytes()).collect();
        let expected_rel_bits: Vec<u32> =
            expected_u16.iter().copied().map(|u| widen_fn(u).to_bits()).collect();
        assert_eq!(
            post_f32_bits, expected_rel_bits,
            "{tag}: L10 in-memory pre-rounded down_exps_scale must match exported checkpoint 0-ULP"
        );
        let edits_txt = s_author.edits_json();
        let shard_fname =
            if indexed { "model-00001-of-00002.safetensors" } else { "model.safetensors" };

        let mut exported_shard_bytes: Vec<Vec<u8>> = Vec::new();
        for (mode_name, dev, use_mmap) in [
            ("gpu_mmap", Device::Gpu, true),
            ("cpu_mmap", Device::Cpu, true),
            ("gpu_nommap", Device::Gpu, false),
            ("cpu_nommap", Device::Cpu, false),
        ] {
            let _mg = MapGuard(rustymetal::map_weight_files());
            rustymetal::set_map_weight_files(use_mmap);
            let mut m_rep = LlamaModel::load(&src_dir, dev).unwrap();
            let s_rep = replay_edits_json(&mut m_rep, Some(&src_dir), &edits_txt).unwrap();
            let patches = collect_patched_tensors(&m_rep, &src_dir, &s_rep).unwrap();
            assert_eq!((patches.len(), patches[0].name.as_str()), (1, scale_l0.as_str()));
            assert_eq!(g4_l0_scale(&m_rep).dtype(), Dtype::F32);
            assert_eq!(g4_l0_scale(&m_rep).to_bits().unwrap(), post_f32_bits);

            let out_dir = work.join(format!("{tag}_{mode_name}"));
            let dh = rustymetal::sha256::format_hex(&s_rep.ops_digest());
            let rep = rustymetal::finetune::save_patched_safetensors_with_metadata(
                &src_dir, &out_dir, &patches, &PatchOpts::default(),
                &[(rustymetal::wsp::WSP_EXPORT_METADATA_KEY, dh.as_str())],
            ).unwrap();
            if indexed {
                assert_eq!((rep.shards_rewritten, rep.shards_linked), (1, 1));
                let s2 = out_dir.join("model-00002-of-00002.safetensors");
                assert!(std::fs::symlink_metadata(s2).unwrap().file_type().is_symlink());
            } else {
                assert_eq!((rep.shards_rewritten, rep.shards_linked), (1, 0));
            }

            let st_base = SafeTensors::open(src_dir.join(shard_fname), Device::Cpu).unwrap();
            let st_out = SafeTensors::open(out_dir.join(shard_fname), Device::Cpu).unwrap();
            let base_info = st_base.tensors().iter().find(|t| t.name == scale_l0).unwrap();
            let out_info = st_out.tensors().iter().find(|t| t.name == scale_l0).unwrap();
            assert_eq!(out_info.dtype, if dt == Dtype::BF16 { "BF16" } else { "F16" });
            assert_eq!(out_info.shape, vec![4]);
            assert_eq!((out_info.begin, out_info.end), (base_info.begin, base_info.end));
            assert_eq!(st_out.raw_bytes(&scale_l0).unwrap(), expected_bytes.as_slice());
            for name in st_base.names() {
                if name != scale_l0 {
                    assert_eq!(st_out.raw_bytes(name).unwrap(), st_base.raw_bytes(name).unwrap());
                }
            }
            exported_shard_bytes.push(std::fs::read(out_dir.join(shard_fname)).unwrap());

            let m_rel = LlamaModel::load(&out_dir, dev).unwrap();
            assert_eq!(g4_l0_scale(&m_rel).to_bits().unwrap(), expected_rel_bits);
        }
        if indexed {
            let edits_path = work.join("bf16_scalar_edits.json");
            std::fs::write(&edits_path, &edits_txt).unwrap();
            let cli_dir = work.join("bf16_cli_out");
            let cli = Command::new(env!("CARGO_BIN_EXE_rustymetal"))
                .args(["wsp", "apply-edits", "--model", src_dir.to_str().unwrap(), "--edits", edits_path.to_str().unwrap(), "--out", cli_dir.to_str().unwrap(), "--low-mem"])
                .output()
                .unwrap();
            assert!(cli.status.success(), "stderr: {}", String::from_utf8_lossy(&cli.stderr));
            exported_shard_bytes.push(std::fs::read(cli_dir.join(shard_fname)).unwrap());
        }
        for w in exported_shard_bytes.windows(2) {
            assert_eq!(w[0], w[1], "{tag}: GPU/CPU/--no-mmap/CLI shard bytes diverged");
        }
    }
}

#[test]
fn gemma4_scalar_export_f32_passthrough_and_unsupported_dtype_fails_closed() {
    use rustymetal::finetune::{PatchOpts, save_patched_safetensors};
    let _serial = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());

    let work = TmpPath::dir("wsp-f32-f64-scalar-export", "work");
    let scale_l0 = format!("{}layers.0.router.per_expert_scale", g4st::PREFIX);

    // 1. F32 `router.per_expert_scale` exports as F32 unchanged at 0-ULP (preserving low 16 bits).
    let f32_src = work.join("f32_src");
    g4st::write_single(&f32_src, &g4st::config_json(), &g4st::tensors());
    let mut m_f32 = LlamaModel::load(&f32_src, Device::Cpu).unwrap();
    rustymetal::wsp::detach_mapped_float_wsp_targets(&mut m_f32).unwrap();
    let mut s_f32 = WeightEditSession::new(&m_f32).unwrap();
    s_f32
        .apply(&mut m_f32, &EditOp::ScaleExpertScalar { layer: 0, expert: 0, scale: f32::from_bits(0x3f70_1234) })
        .unwrap();
    s_f32
        .apply(&mut m_f32, &EditOp::ScaleExpertScalarsBatch { layer: 0, multipliers: vec![(1, f32::from_bits(0x3f88_5678)), (2, 0.75)] })
        .unwrap();
    let want_f32_bits = g4_l0_scale(&m_f32).to_bits().unwrap();
    let f32_edits = s_f32.edits_json();

    let mut m_f32_rep = LlamaModel::load(&f32_src, Device::Gpu).unwrap();
    let s_f32_rep = replay_edits_json(&mut m_f32_rep, Some(&f32_src), &f32_edits).unwrap();
    let f32_patches = collect_patched_tensors(&m_f32_rep, &f32_src, &s_f32_rep).unwrap();
    let f32_out = work.join("f32_out");
    save_patched_safetensors(&f32_src, &f32_out, &f32_patches, &PatchOpts::default()).unwrap();
    let st_f32_base = SafeTensors::open(f32_src.join("model.safetensors"), Device::Cpu).unwrap();
    let st_f32_out = SafeTensors::open(f32_out.join("model.safetensors"), Device::Cpu).unwrap();
    let f32_info = st_f32_out.tensors().iter().find(|t| t.name == scale_l0).unwrap();
    assert_eq!((f32_info.dtype.as_str(), f32_info.shape.as_slice()), ("F32", &[4][..]));
    let want_f32_bytes: Vec<u8> = want_f32_bits.iter().flat_map(|b| b.to_le_bytes()).collect();
    assert_eq!(st_f32_out.raw_bytes(&scale_l0).unwrap(), want_f32_bytes.as_slice());
    for name in st_f32_base.names() {
        if name != scale_l0 {
            assert_eq!(st_f32_out.raw_bytes(name).unwrap(), st_f32_base.raw_bytes(name).unwrap());
        }
    }
    let m_f32_rel = LlamaModel::load(&f32_out, Device::Cpu).unwrap();
    assert_eq!(g4_l0_scale(&m_f32_rel).to_bits().unwrap(), want_f32_bits);

    // 2. Unsupported on-disk dtype (`F64`) fails closed in `save_patched_safetensors` with the
    //    exact pinned error string without creating or mutating `out_dir`.
    let f64_src = work.join("f64_src");
    std::fs::create_dir_all(&f64_src).unwrap();
    std::fs::write(f64_src.join("config.json"), g4st::config_json()).unwrap();
    let mut f64_hdr = format!(
        r#"{{"__metadata__":{{"format":"pt"}},"{scale_l0}":{{"dtype":"F64","shape":[4],"data_offsets":[0,32]}}}}"#
    )
    .into_bytes();
    f64_hdr.resize(f64_hdr.len().div_ceil(8) * 8, b' ');
    let mut f64_file = (f64_hdr.len() as u64).to_le_bytes().to_vec();
    f64_file.extend_from_slice(&f64_hdr);
    f64_file.extend_from_slice(&[0u8; 32]);
    std::fs::write(f64_src.join("model.safetensors"), &f64_file).unwrap();

    let f64_patches = collect_patched_tensors(&m_f32_rep, &f64_src, &s_f32_rep).unwrap();
    let want_f64_err = format!(
        "save_patched_safetensors: modified tensor {scale_l0:?} has F32 [4] but the source tensor has F64 [4]; patched export requires identical dtype and shape (use the full checkpoint export for dtype conversion)"
    );
    let f64_out_absent = work.join("f64_out_absent");
    match save_patched_safetensors(&f64_src, &f64_out_absent, &f64_patches, &PatchOpts::default()) {
        Err(Error::InvalidArgument(msg)) => assert_eq!(msg, want_f64_err),
        other => panic!("expected F64 dtype InvalidArgument refusal, got {other:?}"),
    }
    assert!(!f64_out_absent.exists(), "failed F64 export must not create out_dir");

    let f64_out_existing = work.join("f64_out_existing");
    std::fs::create_dir_all(&f64_out_existing).unwrap();
    let sentinel = Array::from_slice(&[9.0_f32, 8.0, 7.0, 6.0], &[4], Device::Cpu).unwrap();
    safetensors::save(f64_out_existing.join("model.safetensors"), &[(scale_l0.as_str(), &sentinel)], &[("format", "pt")]).unwrap();
    let before_bytes = std::fs::read(f64_out_existing.join("model.safetensors")).unwrap();
    match save_patched_safetensors(&f64_src, &f64_out_existing, &f64_patches, &PatchOpts::default())
    {
        Err(Error::InvalidArgument(msg)) => assert_eq!(msg, want_f64_err),
        other => panic!("expected F64 dtype InvalidArgument refusal, got {other:?}"),
    }
    assert_eq!(std::fs::read(f64_out_existing.join("model.safetensors")).unwrap(), before_bytes);
    let entries: Vec<_> =
        std::fs::read_dir(&f64_out_existing).unwrap().map(|e| e.unwrap().file_name()).collect();
    assert_eq!(entries, vec![std::ffi::OsString::from("model.safetensors")]);

    // 3. Missing source tensor (`read_patched_source_tensor_dtype -> Ok(None)`) still fails closed
    //    in `save_patched_safetensors` with its verbatim missing-tensor refusal strings.
    let no_l0: Vec<_> = g4st::tensors().into_iter().filter(|(n, _)| *n != scale_l0).collect();
    let miss_single = work.join("miss_single");
    g4st::write_single(&miss_single, &g4st::config_json(), &no_l0);
    let miss_patches = collect_patched_tensors(&m_f32_rep, &miss_single, &s_f32_rep).unwrap();
    let miss_out = work.join("miss_out");
    let want_miss_single = format!(
        "save_patched_safetensors: modified tensor {scale_l0:?} is not present in source shard {:?}",
        miss_single.join("model.safetensors")
    );
    match save_patched_safetensors(&miss_single, &miss_out, &miss_patches, &PatchOpts::default()) {
        Err(Error::InvalidArgument(msg)) => assert_eq!(msg, want_miss_single),
        other => panic!("expected single-shard missing-tensor refusal, got {other:?}"),
    }
    assert!(!miss_out.exists());

    let miss_idx = work.join("miss_idx");
    write_two_shard_from_tensors(&miss_idx, &no_l0);
    let miss_idx_patches = collect_patched_tensors(&m_f32_rep, &miss_idx, &s_f32_rep).unwrap();
    let want_miss_idx = format!(
        "save_patched_safetensors: modified tensor {scale_l0:?} is not present in the source checkpoint index {:?}",
        miss_idx.join("model.safetensors.index.json")
    );
    match save_patched_safetensors(&miss_idx, &miss_out, &miss_idx_patches, &PatchOpts::default()) {
        Err(Error::InvalidArgument(msg)) => assert_eq!(msg, want_miss_idx),
        other => panic!("expected indexed missing-tensor refusal, got {other:?}"),
    }
    assert!(!miss_out.exists());
}
