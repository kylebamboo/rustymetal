//! Regression suite for `wsp-safety-detach-and-target-guards` (`rmx-safety.md` §6):
//! - Universal `is_mapped_file()` refusal across non-Inkling2 mapped checkpoints + `0-ULP` detach
//!   & rollback parity (global `alloc::{live_bytes, mapped_bytes}` zero-leak check lives under
//!   `GLOBAL_COUNTERS_LOCK.write()` in `wsp_inkling2::detach_raii_and_cow`).
//! - Fused-v5 & PerExpert `moe_layout` inference preserved after `detach_mapped_float_wsp_targets`
//!   (both via `w0_identity` and `source_dir` header fallback).
//! - Central safe-target allow/denylist (`check_safe_target_name` & `check_safe_edit_op`) and
//!   default-frozen routed experts across `WeightEditSession::apply`, `replay_edits_json`,
//!   `load_state`, and `apply_wsp_patch_str`.
//! - `TargetKey::PleTable(id)` `Error::Unsupported` refusal in `save_patched_gguf_cow` and
//!   `collect_patched_tensors`.
//! - `LFM2` vs `Nemotron-H` refusal labels in `check_wsp_supported`.

use crate::tmp_path::TmpPath;
use crate::{dense_down_bits, moe_down_bits, write_dense_bf16, write_moe_bf16, write_tiny_tokenizer};
use rustymetal::finetune::PatchSource;
use rustymetal::gguf::{GgmlType, Value};
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use rustymetal::json;
use rustymetal::lfm2::Lfm2Config;
use rustymetal::moe::Experts;
use rustymetal::nemotron_h::{NemotronHConfig, NemotronHExtra};
use rustymetal::nn::{Config, FeedForward, Linear, LlamaModel, Weights};
use rustymetal::ple::PleTable;
use rustymetal::wsp::ops::check_safe_target_name;
use rustymetal::wsp::patch::{apply_wsp_patch_str, apply_wsp_patch_str_with_routed_experts};
use rustymetal::wsp::report::{MoeTensorLayout, collect_patched_tensors, replay_edits_json};
use rustymetal::wsp::{
    ColumnTarget, EditOp, ExpertTarget, WeightEditSession, check_wsp_supported,
    detach_mapped_float_wsp_targets, save_patched_gguf_cow,
};
use rustymetal::{Array, Device, Dtype, Error, safetensors};
use std::path::Path;

const MAPPED_REFUSAL_EXACT: &str =
    "WSP in-place edit refused: weight Storage is file-mapped (call detach_mapped_float_wsp_targets before WeightEditSession::new)";

fn safe_target_err_exact(name: &str) -> String {
    format!(
        "wsp: target {name} is frozen by default safe-target policy (decay/conv, MLA/DSA, mHC, or routed expert)"
    )
}

fn write_per_expert_moe_bf16(
    dir: &Path,
    num_layers: usize,
    d: usize,
    f_exp: usize,
    num_e: usize,
    top_k: usize,
    seed: u64,
) {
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
        for e in 0..num_e {
            add(format!("{lp}.mlp.experts.{e}.gate_proj.weight"), &[f_exp, d], 0.25, 0.0);
            add(format!("{lp}.mlp.experts.{e}.up_proj.weight"), &[f_exp, d], 0.25, 0.0);
            add(format!("{lp}.mlp.experts.{e}.down_proj.weight"), &[d, f_exp], 0.25, 0.0);
        }
        add(format!("{lp}.input_layernorm.weight"), &[d], 0.1, 1.0);
        add(format!("{lp}.post_attention_layernorm.weight"), &[d], 0.1, 1.0);
    }
    add("model.norm.weight".into(), &[d], 0.1, 1.0);
    let refs: Vec<(&str, &Array)> = arrs.iter().map(|(n, a)| (n.as_str(), a)).collect();
    safetensors::save(dir.join("model.safetensors"), &refs, &[("format", "pt")]).unwrap();
}

#[test]
fn mapped_storage_refused_universally_and_detach_preserves_0ulp() {
    let _g = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let work = TmpPath::dir("wsp-safety-mapped", "work");
    let dense_dir = work.join("dense");
    write_dense_bf16(&dense_dir, 2, 16, 12, 0x1122_3344_5566_7788);

    let mut model = LlamaModel::load(&dense_dir, Device::Cpu).unwrap();
    assert!(model.inkling2.is_none(), "must test non-Inkling2 mapped checkpoint");
    let w_is_mapped = match &model.layers[0].mlp {
        FeedForward::Dense(mlp) => match &mlp.down {
            Linear::Dense { w, .. } => w.is_mapped_weight(),
            _ => unreachable!(),
        },
        _ => unreachable!(),
    };
    assert!(w_is_mapped, "loaded safetensors dense down_proj must start file-mapped");

    let orig_bits = dense_down_bits(&model, 0);

    // Universal mapped-storage refusal before detach.
    let mut sess = WeightEditSession::new(&model).unwrap();
    let err = sess
        .apply(
            &mut model,
            &EditOp::ScaleColumns {
                layer: 0,
                target: ColumnTarget::DenseMlp,
                cols: vec![0, 1],
                scale: 0.5,
            },
        )
        .unwrap_err();
    match err {
        Error::Unsupported(msg) => assert_eq!(msg, MAPPED_REFUSAL_EXACT),
        other => panic!("expected Error::Unsupported, got {other:?}"),
    }
    assert_eq!(dense_down_bits(&model, 0), orig_bits, "refused edit must leave weights 0-ULP");
    drop(sess);

    // Detach preserves bits 0-ULP and removes mapped flag on target tensors.
    let detached = detach_mapped_float_wsp_targets(&mut model).unwrap();
    assert!(detached > 0, "expected detached target tensors");
    let w_after_detach = match &model.layers[0].mlp {
        FeedForward::Dense(mlp) => match &mlp.down {
            Linear::Dense { w, .. } => w.is_mapped_weight(),
            _ => unreachable!(),
        },
        _ => unreachable!(),
    };
    assert!(!w_after_detach, "detached dense down_proj must no longer be file-mapped");
    assert_eq!(dense_down_bits(&model, 0), orig_bits, "detach must be 0-ULP bit-exact");

    // Edit + 0-ULP rollback on detached weights.
    let mut sess = WeightEditSession::new(&model).unwrap();
    sess.snapshot();
    sess.apply(
        &mut model,
        &EditOp::ScaleColumns {
            layer: 0,
            target: ColumnTarget::DenseMlp,
            cols: vec![0, 1],
            scale: 0.5,
        },
    )
    .unwrap();
    assert_ne!(dense_down_bits(&model, 0), orig_bits);
    sess.rollback(&mut model).unwrap();
    assert_eq!(dense_down_bits(&model, 0), orig_bits, "rollback must be 0-ULP bit-exact");
}

#[test]
fn fused_v5_and_per_expert_moe_layout_preserved_after_detach() {
    let _g = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let work = TmpPath::dir("wsp-safety-moe-layout", "work");

    // 1. Fused-v5 MoE checkpoint (`mlp.experts.{gate_up_proj,down_proj}`).
    let fused_dir = work.join("fused_moe");
    write_moe_bf16(&fused_dir, 2, 16, 12, 4, 2, 0x2233_4455_6677_8899);
    let mut fused_model = LlamaModel::load(&fused_dir, Device::Cpu).unwrap();
    let fused_mapped_before = match &fused_model.layers[0].mlp {
        FeedForward::Moe(moe) => match &moe.down {
            Experts::Dense { w } => w.is_mapped_weight(),
            _ => unreachable!(),
        },
        _ => unreachable!(),
    };
    assert!(fused_mapped_before, "fused-v5 moe.down must start file-mapped");

    // Universal mapped refusal also fires on MoE experts when opted in before detach.
    let mut pre_sess = WeightEditSession::new(&fused_model).unwrap();
    pre_sess.set_allow_routed_experts(true);
    let err = pre_sess
        .apply(
            &mut fused_model,
            &EditOp::ScaleExpertColumns {
                layer: 0,
                target: ExpertTarget::MoeDown,
                expert: 0,
                cols: vec![0],
                scale: 0.5,
            },
        )
        .unwrap_err();
    match err {
        Error::Unsupported(msg) => assert_eq!(msg, MAPPED_REFUSAL_EXACT),
        other => panic!("expected Error::Unsupported, got {other:?}"),
    }
    drop(pre_sess);

    // Detach fused-v5 weights: `!w.is_mapped_weight()`, yet `moe_layout` stays `FusedV5`.
    let orig_moe_bits = moe_down_bits(&fused_model, 0);
    detach_mapped_float_wsp_targets(&mut fused_model).unwrap();
    let fused_mapped_after = match &fused_model.layers[0].mlp {
        FeedForward::Moe(moe) => match &moe.down {
            Experts::Dense { w } => w.is_mapped_weight(),
            _ => unreachable!(),
        },
        _ => unreachable!(),
    };
    assert!(!fused_mapped_after, "detached fused-v5 moe.down must not be mapped");
    assert_eq!(moe_down_bits(&fused_model, 0), orig_moe_bits, "MoE detach must be 0-ULP");

    let mut sess = WeightEditSession::new(&fused_model).unwrap();
    assert_eq!(
        sess.moe_layout(),
        MoeTensorLayout::FusedV5,
        "detached fused-v5 MoE must stay FusedV5 (via w0_identity)"
    );
    sess.set_allow_routed_experts(true);
    sess.snapshot();
    sess.apply(
        &mut fused_model,
        &EditOp::ScaleExpertColumns {
            layer: 0,
            target: ExpertTarget::MoeDown,
            expert: 1,
            cols: vec![0, 2],
            scale: 0.5,
        },
    )
    .unwrap();
    assert!(sess.commit());

    let edits_json = sess.edits_json();
    assert!(
        edits_json.contains("model.layers.0.mlp.experts.down_proj"),
        "expected fused tensor name in edits.json: {edits_json}"
    );
    assert!(
        !edits_json.contains("experts.1.down_proj.weight"),
        "detached fused-v5 must not emit per-expert name: {edits_json}"
    );
    let patched = collect_patched_tensors(&fused_model, &fused_dir, &sess).unwrap();
    let fused_entry = patched
        .iter()
        .find(|p| p.name == "model.layers.0.mlp.experts.down_proj")
        .expect("expected PatchSource::Whole for fused-v5 tensor");
    assert!(
        matches!(fused_entry.source, PatchSource::Whole(_)),
        "expected PatchSource::Whole for fused-v5"
    );

    // Fallback path: `from_weights` has `w0_identity == None`; detached fused-v5 stays `FusedV5`
    // (never misclassified as `PerExpert` just because `!w.is_mapped_weight()`).
    let fused_cfg = Config::from_json(&json::parse_bytes(&std::fs::read(fused_dir.join("config.json")).unwrap()).unwrap()).unwrap();
    let fused_w = Weights::open_dir(&fused_dir, Device::Cpu).unwrap();
    let mut fused_no_id = LlamaModel::from_weights(fused_cfg, &fused_w, Device::Cpu).unwrap();
    drop(fused_w);
    assert!(fused_no_id.w0_identity().is_none());
    detach_mapped_float_wsp_targets(&mut fused_no_id).unwrap();
    let sess_fallback = WeightEditSession::new(&fused_no_id).unwrap();
    assert_eq!(
        sess_fallback.moe_layout(),
        MoeTensorLayout::FusedV5,
        "detached fused-v5 MoE must stay FusedV5 even when w0_identity is None"
    );

    // 2. Per-expert MoE checkpoint (`mlp.experts.{e}.down_proj.weight`) stays `PerExpert` post-detach.
    let per_dir = work.join("per_expert_moe");
    write_per_expert_moe_bf16(&per_dir, 1, 16, 12, 4, 2, 0x3344_5566_7788_99aa);
    let mut per_model = LlamaModel::load(&per_dir, Device::Cpu).unwrap();
    detach_mapped_float_wsp_targets(&mut per_model).unwrap();
    let per_sess = WeightEditSession::new(&per_model).unwrap();
    assert_eq!(
        per_sess.moe_layout(),
        MoeTensorLayout::PerExpert,
        "per-expert MoE must infer PerExpert via w0_identity"
    );
}

#[test]
fn safe_target_allowlist_denylist_and_routed_expert_policy() {
    let _g = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());

    // 1. Static central allow/denylist (`check_safe_target_name`):
    let always_denied = [
        // Decay / conv gates
        "model.layers.0.linear_attn.a_log",
        "model.layers.0.linear_attn.dt_bias",
        "model.layers.0.linear_attn.beta_proj.weight",
        "model.layers.0.linear_attn.conv_weight",
        "blk.0.ssm_a",
        "blk.0.ssm_conv1d.weight",
        // MLA / DSA bottlenecks
        "model.layers.0.self_attn.kv_a_proj_with_mqa.weight",
        "model.layers.0.self_attn.q_a_proj.weight",
        "model.layers.0.self_attn.w_uk.weight",
        "model.layers.0.self_attn.indexer.wk.weight",
        "model.layers.0.self_attn.kv_a",
        "model.layers.0.self_attn.q_a",
        // mHC Sinkhorn biases
        "model.layers.0.b_pre",
        "model.layers.0.b_post",
        "model.layers.0.b_res",
        // Non-down routed expert projections (never allowed even with allow_routed_experts)
        "model.layers.0.mlp.experts.0.gate_proj.weight",
    ];
    for name in always_denied {
        for allow_routed in [false, true] {
            let err = check_safe_target_name(name, allow_routed).unwrap_err();
            match err {
                Error::Unsupported(msg) => {
                    assert_eq!(msg, safe_target_err_exact(name), "name={name}, allow={allow_routed}");
                }
                other => panic!("expected Error::Unsupported for {name}, got {other:?}"),
            }
        }
    }

    let always_allowed = [
        "model.layers.0.self_attn.o_proj.weight",
        "model.layers.0.mlp.down_proj.weight",
        "model.layers.0.mlp.shared_expert.down_proj.weight",
        "model.layers.0.mlp.shared_experts.down_proj.weight",
        "blk.0.ssm_out.weight",
        "blk.0.kda_out.weight",
    ];
    for name in always_allowed {
        check_safe_target_name(name, false).unwrap_or_else(|e| panic!("expected Ok for {name}: {e}"));
    }

    let routed_names = [
        "model.layers.0.mlp.experts.down_proj",
        "model.layers.0.mlp.experts.0.down_proj.weight",
        "blk.0.ffn_down_exps.weight",
        "layer.0.moe_down.expert.1",
        "layer.0.moe_down_parallel.expert.2",
    ];
    for name in routed_names {
        let err = check_safe_target_name(name, false).unwrap_err();
        match err {
            Error::Unsupported(msg) => assert_eq!(msg, safe_target_err_exact(name)),
            other => panic!("expected Error::Unsupported for {name}, got {other:?}"),
        }
        check_safe_target_name(name, true)
            .unwrap_or_else(|e| panic!("expected Ok with allow_routed_experts for {name}: {e}"));
    }

    // 2. Runtime enforcement in `WeightEditSession::apply`, `replay_edits_json`, `load_state`,
    //    and `apply_wsp_patch_str`.
    let work = TmpPath::dir("wsp-safety-routed-policy", "work");
    let moe_dir = work.join("moe");
    write_moe_bf16(&moe_dir, 1, 16, 12, 4, 2, 0x4455_6677_8899_aabb);
    let mut model = LlamaModel::load(&moe_dir, Device::Cpu).unwrap();
    detach_mapped_float_wsp_targets(&mut model).unwrap();
    let orig_bits = moe_down_bits(&model, 0);

    let mut sess = WeightEditSession::new(&model).unwrap();
    assert!(!sess.allow_routed_experts(), "allow_routed_experts must default to false");

    let op = EditOp::ScaleExpertColumns {
        layer: 0,
        target: ExpertTarget::MoeDown,
        expert: 0,
        cols: vec![0, 1],
        scale: 0.5,
    };
    let expected_op_err = safe_target_err_exact("layer.0.moe_down.expert.0");
    match sess.apply(&mut model, &op).unwrap_err() {
        Error::Unsupported(msg) => assert_eq!(msg, expected_op_err),
        other => panic!("expected Error::Unsupported, got {other:?}"),
    }
    assert_eq!(moe_down_bits(&model, 0), orig_bits, "refused expert op must leave weights 0-ULP");

    // `set_routed_experts_only(true)` implies `allow_routed_experts() == true`.
    sess.set_routed_experts_only(true);
    assert!(sess.allow_routed_experts());
    sess.snapshot();
    sess.apply(&mut model, &op).unwrap();
    let edited_bits = moe_down_bits(&model, 0);
    assert_ne!(edited_bits, orig_bits);
    assert!(sess.commit());

    let edits_json = sess.edits_json();
    let state_path = work.join("session.json");
    sess.save_state(&model, &state_path).unwrap();

    // Fresh mapped model: default `replay_edits_json` refuses routed experts fail-closed.
    let mut fresh_replay = LlamaModel::load(&moe_dir, Device::Cpu).unwrap();
    match replay_edits_json(&mut fresh_replay, Some(&moe_dir), &edits_json) {
        Err(Error::Unsupported(msg)) => assert_eq!(msg, expected_op_err),
        Err(other) => panic!("expected Error::Unsupported from replay_edits_json, got {other:?}"),
        Ok(_) => panic!("expected replay_edits_json to refuse routed experts by default"),
    }
    assert_eq!(moe_down_bits(&fresh_replay, 0), orig_bits);

    // Opt-in replay detaches mapped storage unconditionally and reproduces edited bits 0-ULP.
    let _replayed = WeightEditSession::replay_edits_json_with_routed_experts(
        &mut fresh_replay,
        Some(&moe_dir),
        &edits_json,
        true,
    )
    .unwrap();
    let replayed_mapped = match &fresh_replay.layers[0].mlp {
        FeedForward::Moe(moe) => match &moe.down {
            Experts::Dense { w } => w.is_mapped_weight(),
            _ => unreachable!(),
        },
        _ => unreachable!(),
    };
    assert!(!replayed_mapped, "replay must unconditionally detach non-Inkling2 mapped weights");
    assert_eq!(moe_down_bits(&fresh_replay, 0), edited_bits, "opt-in replay must match 0-ULP");

    // Fresh model: default `load_state` refuses routed experts; opt-in `load_state_with_routed_experts` succeeds 0-ULP.
    let mut fresh_state = LlamaModel::load(&moe_dir, Device::Cpu).unwrap();
    detach_mapped_float_wsp_targets(&mut fresh_state).unwrap();
    match WeightEditSession::load_state(&mut fresh_state, &state_path) {
        Err(Error::Unsupported(msg)) => assert_eq!(msg, expected_op_err),
        Err(other) => panic!("expected Error::Unsupported from load_state, got {other:?}"),
        Ok(_) => panic!("expected load_state to refuse routed experts by default"),
    }
    assert_eq!(moe_down_bits(&fresh_state, 0), orig_bits);
    let _loaded =
        WeightEditSession::load_state_with_routed_experts(&mut fresh_state, &state_path, true)
            .unwrap();
    assert_eq!(moe_down_bits(&fresh_state, 0), edited_bits, "opt-in load_state must match 0-ULP");

    // Fresh mapped model: default `apply_wsp_patch_str` refuses routed experts; opt-in succeeds 0-ULP.
    let mut fresh_patch = LlamaModel::load(&moe_dir, Device::Cpu).unwrap();
    match apply_wsp_patch_str(&mut fresh_patch, Some(&moe_dir), &edits_json).unwrap_err() {
        Error::Unsupported(msg) => assert_eq!(msg, expected_op_err),
        other => panic!("expected Error::Unsupported from apply_wsp_patch_str, got {other:?}"),
    }
    assert_eq!(moe_down_bits(&fresh_patch, 0), orig_bits);
    apply_wsp_patch_str_with_routed_experts(&mut fresh_patch, Some(&moe_dir), &edits_json, true)
        .unwrap();
    assert_eq!(moe_down_bits(&fresh_patch, 0), edited_bits, "opt-in patch must match 0-ULP");
}

#[test]
fn ple_table_gguf_export_returns_unsupported_verbatim() {
    let _g = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let work = TmpPath::dir("wsp-safety-ple-gguf", "work");

    // Minimal valid single-shard GGUF for header inspection.
    let base_gguf = work.join("base.gguf");
    let out_gguf = work.join("out.gguf");
    let md = vec![("general.architecture".into(), Value::String("llama".into()))];
    let specs = vec![TensorSpec {
        name: "blk.0.ffn_down.weight".into(),
        ty: GgmlType::F32,
        dims: vec![4, 4],
    }];
    let f = std::fs::File::create(&base_gguf).unwrap();
    let mut w = GgufWriter::new(f, &md, specs).unwrap();
    w.write_tensor(&[0u8; 4 * 4 * 4]).unwrap();
    w.finish().unwrap();

    // Load dense Gemma 4 checkpoint, detach, attach synthetic in-memory PleTable(0), apply DampPleRows.
    let g4_dir = work.join("gemma4");
    crate::gemma4_safetensors::write_checkpoint(&g4_dir);
    let mut g4_model = LlamaModel::load(&g4_dir, Device::Cpu).unwrap();
    detach_mapped_float_wsp_targets(&mut g4_model).unwrap();
    let mem_tbl = PleTable::from_f32(vec![1.0_f32; 8 * 4], 8, 4).unwrap();
    g4_model.gemma4.as_mut().unwrap().ple = Some(rustymetal::gemma4::Gemma4Ple {
        dim: 4,
        table: mem_tbl,
        model_projection: Linear::Dense {
            w: Array::from_slice(&[0.0_f32; 4 * 2], &[4, 2], Device::Cpu).unwrap(),
            bias: None,
        },
        projection_norm: rustymetal::nn::RmsNorm::new(
            Array::from_slice(&[1.0_f32; 4], &[4], Device::Cpu).unwrap(),
            1e-6,
        ),
        s_p: 1.0,
        s_ctx: 1.0,
        s_comb: 1.0,
    });
    let mut sess = WeightEditSession::new(&g4_model).unwrap();
    sess.snapshot();
    sess.apply(
        &mut g4_model,
        &EditOp::DampPleRows {
            table_id: 0,
            rows: vec![0, 1],
            scale_f32_bits: 0.5_f32.to_bits(),
            ple_shard_sha256: String::new(),
        },
    )
    .unwrap();
    assert!(sess.commit());

    let err = save_patched_gguf_cow(&base_gguf, &out_gguf, &g4_model, &sess).unwrap_err();
    match err {
        Error::Unsupported(msg) => {
            assert_eq!(msg, "save_patched_gguf_cow: host-only PleTable(0) cannot be exported into GGUF");
        }
        other => panic!("expected Error::Unsupported for PleTable GGUF export, got {other:?}"),
    }
    assert!(!out_gguf.exists(), "failed GGUF export must not create out_gguf");
}

#[test]
fn ple_table_safetensors_collect_returns_unsupported_verbatim() {
    const PLE_ST_REFUSAL_EXACT: &str =
        "collect_patched_tensors: host-only PleTable(0) cannot be exported into safetensors";

    let _g = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let work = TmpPath::dir("wsp-safety-ple-safetensors", "work");

    // Load dense Gemma 4 checkpoint, detach, and attach synthetic in-memory PleTable(0).
    let g4_dir = work.join("gemma4");
    crate::gemma4_safetensors::write_checkpoint(&g4_dir);
    let mut g4_model = LlamaModel::load(&g4_dir, Device::Cpu).unwrap();
    detach_mapped_float_wsp_targets(&mut g4_model).unwrap();
    let mem_tbl = PleTable::from_f32(vec![1.0_f32; 8 * 4], 8, 4).unwrap();
    g4_model.gemma4.as_mut().unwrap().ple = Some(rustymetal::gemma4::Gemma4Ple {
        dim: 4,
        table: mem_tbl,
        model_projection: Linear::Dense {
            w: Array::from_slice(&[0.0_f32; 4 * 2], &[4, 2], Device::Cpu).unwrap(),
            bias: None,
        },
        projection_norm: rustymetal::nn::RmsNorm::new(
            Array::from_slice(&[1.0_f32; 4], &[4], Device::Cpu).unwrap(),
            1e-6,
        ),
        s_p: 1.0,
        s_ctx: 1.0,
        s_comb: 1.0,
    });

    let ple_op = EditOp::DampPleRows {
        table_id: 0,
        rows: vec![0, 1],
        scale_f32_bits: 0.5_f32.to_bits(),
        ple_shard_sha256: String::new(),
    };
    let dense_op = EditOp::ScaleColumns {
        layer: 0,
        target: ColumnTarget::DenseMlp,
        cols: vec![0, 1],
        scale: 0.5,
    };

    // 1. Standalone DampPleRows fails closed with exact Error::Unsupported; rollback restores Ok([]).
    let mut sess = WeightEditSession::new(&g4_model).unwrap();
    sess.snapshot();
    sess.apply(&mut g4_model, &ple_op).unwrap();
    match collect_patched_tensors(&g4_model, &g4_dir, &sess) {
        Err(Error::Unsupported(msg)) => assert_eq!(msg, PLE_ST_REFUSAL_EXACT),
        Err(other) => {
            panic!("expected Error::Unsupported for standalone PleTable collect, got {other:?}")
        }
        Ok(p) => panic!("expected Error::Unsupported, got Ok({} patches)", p.len()),
    }
    sess.rollback(&mut g4_model).unwrap();
    assert!(sess.applied_edits().is_empty());
    let empty_patches = collect_patched_tensors(&g4_model, &g4_dir, &sess).unwrap();
    assert!(empty_patches.is_empty());

    // 2. Mixed session (committed DenseMlp + DampPleRows) fails closed with exact Error::Unsupported;
    //    rolling back DampPleRows restores Ok([DenseMlp]).
    sess.snapshot();
    sess.apply(&mut g4_model, &dense_op).unwrap();
    assert!(sess.commit());
    let before_ple = collect_patched_tensors(&g4_model, &g4_dir, &sess).unwrap();
    assert_eq!(before_ple.len(), 1);
    let expected_dense_name = before_ple[0].name.clone();
    assert!(
        expected_dense_name.ends_with("layers.0.mlp.down_proj.weight"),
        "unexpected dense patch name: {expected_dense_name}"
    );
    drop(before_ple);

    sess.snapshot();
    sess.apply(&mut g4_model, &ple_op).unwrap();
    match collect_patched_tensors(&g4_model, &g4_dir, &sess) {
        Err(Error::Unsupported(msg)) => assert_eq!(msg, PLE_ST_REFUSAL_EXACT),
        Err(other) => {
            panic!("expected Error::Unsupported for mixed Dense+PleTable collect, got {other:?}")
        }
        Ok(p) => panic!("expected Error::Unsupported, got Ok({} patches)", p.len()),
    }

    sess.rollback(&mut g4_model).unwrap();
    assert_eq!(sess.applied_edits().len(), 1);
    let after_rollback = collect_patched_tensors(&g4_model, &g4_dir, &sess).unwrap();
    assert_eq!(after_rollback.len(), 1);
    assert_eq!(after_rollback[0].name, expected_dense_name);
    drop(after_rollback);

    // 3. Opposite order (committed DampPleRows followed by DenseMlp) also fails closed.
    sess.snapshot();
    sess.apply(&mut g4_model, &ple_op).unwrap();
    assert!(sess.commit());
    sess.snapshot();
    sess.apply(&mut g4_model, &dense_op).unwrap();
    assert!(sess.commit());
    match collect_patched_tensors(&g4_model, &g4_dir, &sess) {
        Err(Error::Unsupported(msg)) => assert_eq!(msg, PLE_ST_REFUSAL_EXACT),
        Err(other) => panic!(
            "expected Error::Unsupported for committed PleTable+Dense collect, got {other:?}"
        ),
        Ok(p) => panic!("expected Error::Unsupported, got Ok({} patches)", p.len()),
    }
}

#[test]
fn lfm2_and_nemotron_h_refusal_labels_exact() {
    let _g = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let work = TmpPath::dir("wsp-safety-lfm2-label", "work");
    let dense_dir = work.join("dense");
    write_dense_bf16(&dense_dir, 1, 16, 12, 0x5566_7788_99aa_bbcc);
    let mut model = LlamaModel::load(&dense_dir, Device::Cpu).unwrap();

    let make_nh = |lfm2: Option<Lfm2Config>| NemotronHExtra {
        config: NemotronHConfig {
            mamba: None,
            lfm2,
            kinds: Vec::new(),
            ff: Vec::new(),
            num_experts: 0,
            num_experts_per_tok: 0,
            norm_topk_prob: false,
            routed_scale: 1.0,
        },
        layers: Vec::new(),
    };

    model.nemotron_h = Some(Box::new(make_nh(Some(Lfm2Config { conv_kernel: 3 }))));
    assert_eq!(
        crate::err_msg(model.steerable_layers().unwrap_err()),
        "residual steering is not supported on LFM2 models"
    );
    assert!(
        crate::err_msg(model.pre_mlp_states_at(&[1, 2], &[0]).unwrap_err()).contains("LFM2")
    );
    match check_wsp_supported(&model).unwrap_err() {
        Error::Unsupported(msg) => {
            assert!(msg.contains("requires at least one float"), "unexpected empty LFM2 err: {msg}");
        }
        other => panic!("expected Error::Unsupported for empty LFM2, got {other:?}"),
    }

    model.nemotron_h = Some(Box::new(make_nh(None)));
    assert_eq!(
        crate::err_msg(model.steerable_layers().unwrap_err()),
        "residual steering is not supported on Nemotron-H models"
    );
    assert!(
        crate::err_msg(model.pre_mlp_states_at(&[1, 2], &[0]).unwrap_err()).contains("Nemotron-H")
    );
    match check_wsp_supported(&model).unwrap_err() {
        Error::Unsupported(msg) => {
            assert!(msg.contains("requires at least one float"), "unexpected empty NH err: {msg}");
        }
        other => panic!("expected Error::Unsupported for empty Nemotron-H, got {other:?}"),
    }
}
