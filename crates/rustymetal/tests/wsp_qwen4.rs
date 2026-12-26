//! Tiny synthetic dense Qwen4 end-to-end probes, edits, and expert LoRA.
#[path = "support/tiny_qwen4.rs"]
mod tiny_qwen4;
#[path = "support/tmp_path.rs"]
mod tmp_path;
#[path = "wsp_qwen4/cli.rs"]
mod cli;

use reference::{dtype::Dtype, ops};
use rustymetal::gguf::Gguf;
use rustymetal::lora::{LoraAdapter, LoraConfig, LoraTrainer, Module, estimate_memory};
use rustymetal::moe::Experts;
use rustymetal::nn::{FeedForward, LlamaModel};
use rustymetal::offload::{OffloadMode, OffloadOptions};
use rustymetal::steer::MlpActivationKind;
use rustymetal::wsp::{ColumnTarget, EditOp, ExpertTarget, WeightEditSession};
use rustymetal::{Array, Device, Result};
use std::path::Path;
use tmp_path::TmpPath;

fn load(path: &Path, device: Device, opts: &OffloadOptions) -> Result<LlamaModel> {
    Gguf::open_with_offload(path, device, opts)?.load_model_with_offload(Default::default(), opts)
}

fn embed_bits(model: &LlamaModel) -> Result<Vec<u32>> {
    let rustymetal::nn::Linear::Dense { w, .. } = model.embed.linear() else { panic!("expected dense embedding") };
    w.to_bits()
}

fn down(model: &LlamaModel, layer: usize) -> &Array {
    let FeedForward::Moe(m) = &model.layers[layer].mlp else { panic!("expected routed MoE") };
    let Experts::Dense { w } = &m.down else { panic!("expected dense experts") };
    w
}

fn frozen_weight_sha(model: &LlamaModel, edited_down: &[u32]) -> Result<String> {
    let edited_shape = down(model, 3).shape();
    let mut sha = rustymetal::sha256::Sha256::new();
    let mut found = 0;
    for array in rustymetal::lora::base_arrays(model) {
        let bits = array.to_bits()?;
        let slice = if array.shape() == edited_shape && bits == edited_down {
            found += 1;
            &bits[array.size() / array.shape()[0]..]
        } else {
            bits.as_slice()
        };
        for &b in slice {
            sha.update(&b.to_le_bytes()[..array.dtype().size()]);
        }
    }
    assert_eq!(found, 1, "the edited expert stack must occur once in base_arrays");
    Ok(sha.finalize_hex())
}

#[test]
fn dense_qwen4_large_experts_stay_mapped() -> Result<()> {
    let file = TmpPath::new("qwen4-dense-large", "model.gguf");
    tiny_qwen4::write_dense(&file, 2048)?;
    let model = load(&file, Device::Cpu, &Default::default())?;
    assert!(down(&model, 0).is_mapped_weight());
    assert!(model.is_dense_float());
    let identity = model.w0_identity().ok_or_else(|| rustymetal::Error::Internal("missing W0 identity".into()))?;
    assert_eq!(identity.source_kind, "gguf");
    assert_eq!(identity.w0_sha256.len(), 64);
    Ok(())
}

#[test]
fn qwen4_dense_gate_inspects_mtp_indexer_and_experts() -> Result<()> {
    use rustymetal::nn::Mixer;
    use rustymetal::qwen4::Qwen4MtpHead;
    let dense = TmpPath::new("qwen4-dense-mtp", "model.gguf");
    let quantized = TmpPath::new("qwen4-quantized-mtp", "model.gguf");
    tiny_qwen4::write_dense(&dense, 4)?;
    tiny_qwen4::write(&quantized, &[])?;
    let mut model = load(&dense, Device::Cpu, &Default::default())?;
    let quant = load(&quantized, Device::Cpu, &Default::default())?;
    let block = &model.layers[3];
    let Mixer::Attention(attn) = &block.mixer else { panic!("expected QSA") };
    let q4 = model.qwen4.as_mut().unwrap();
    let mut mtp = Box::new(Qwen4MtpHead {
        enorm: block.input_norm.clone(), hnorm_w: block.input_norm.weight.clone(),
        eh_proj: attn.o.clone(), hc_attn: q4.layers[3].hc_attn.clone(), attn: attn.clone(),
        indexer: q4.layers[3].indexer.clone(), hc_ffn: q4.layers[3].hc_ffn.clone(),
        ffn: block.mlp.clone(), hc_head: q4.head_hc.clone(), eps: 1e-6,
    });
    let dense_indexer = mtp.indexer.clone();
    mtp.indexer.as_mut().unwrap().q_proj = quant.embed.linear().clone();
    q4.mtp = Some(mtp);
    assert_eq!(model.weight_kind_summary(), "GGUF");
    assert!(!model.is_dense_float());
    assert!(matches!(WeightEditSession::new(&model), Err(rustymetal::Error::Unsupported(s)) if
        s == "WSP requires dense floating-point Qwen4 trunk weights"));
    let mtp = model.qwen4.as_mut().unwrap().mtp.as_mut().unwrap();
    mtp.indexer = dense_indexer;
    mtp.ffn = quant.layers[3].mlp.clone();
    assert_eq!(model.weight_kind_summary(), "GGUF");
    assert!(!model.is_dense_float());
    assert!(matches!(WeightEditSession::new(&model), Err(rustymetal::Error::Unsupported(s)) if
        s == "WSP requires dense floating-point Qwen4 trunk weights"));
    Ok(())
}

#[test]
fn qwen4_exact_probes_and_pullback_gpu_cpu_zero_ulp() -> Result<()> {
    let file = TmpPath::new("qwen4-dense-probes", "model.gguf");
    tiny_qwen4::write_dense(&file, 4)?;
    let tokens = [1, 8, 5, 13, 21, 9];
    let mut expected = None;
    for device in [Device::Cpu, Device::Gpu] {
        let mut model = load(&file, device, &Default::default())?;
        let h = rustymetal::qwen4::probe_hidden_states(&model, &tokens, &[3], None)?;
        assert_eq!(h[0].to_bits()?, model.hidden_states(&tokens)?.to_bits()?);
        let record = rustymetal::wsp::miner::LabeledContrastiveSpan {
            prompt_tokens: tokens.to_vec(), neg_span: (2, 6), pos_span: (2, 6),
            pos_tokens: None, kl_anchor_pos: None, domain_bucket: None,
        };
        let report = rustymetal::wsp::probe_depth_t0(&model, &[record], Some(&[3]), 0.5)?;
        let full = model.logits_from_hidden(&model.hidden_states(&tokens)?)?.try_astype(Dtype::F32)?.to_vec()?;
        let vocab = model.config.vocab_size;
        let mut mean = 0.0_f64;
        for (row, &target) in full.chunks_exact(vocab).skip(1).zip(&tokens[2..]) {
            mean += reference::kl::log_softmax_t0(row)[target as usize];
        }
        mean *= 0.25;
        assert_eq!(report.final_mean_log_prob.to_bits(), mean.to_bits());
        let bits = qwen4_probe_bits(&model, &tokens)?;
        model.exec_mode = rustymetal::ExecMode::Fast;
        assert_eq!(bits, qwen4_probe_bits(&model, &tokens)?);
        if let Some(cpu) = &expected {
            assert_eq!(cpu, &bits);
        } else {
            expected = Some(bits);
        }
    }
    Ok(())
}

fn qwen4_probe_bits(model: &LlamaModel, tokens: &[u32]) -> Result<Vec<Vec<u32>>> {
    use rustymetal::qwen4::{probe_attention_pullback, probe_ffn_pullback, probe_hidden_states, probe_mlp_activations};
    let taps = probe_mlp_activations(model, tokens, &[1, 3], Some(&[2, 4]), 1)?;
    let mut bits = vec![probe_hidden_states(model, tokens, &[3], None)?[0].to_bits()?];
    for tap in taps {
        let MlpActivationKind::Moe {
            idx, weights, expert_act, shared_act: Some(shared), shared_gate: Some(gate),
        } = tap.kind else {
            panic!("expected routed activations and separate shared-expert gate");
        };
        bits.extend([idx.to_bits()?, weights.to_bits()?, expert_act.to_bits()?, shared.to_bits()?, gate.to_bits()?]);
    }
    let d = vec![0.125; model.config.hidden_size];
    let pulled = probe_ffn_pullback(model, tokens, 3, &[2, 4], &d)?;
    assert_ne!(pulled.try_slice(0, 0, 1)?.to_bits()?, pulled.try_slice(0, 1, 2)?.to_bits()?);
    bits.push(pulled.to_bits()?);
    let (attn, attention_direction) = probe_attention_pullback(model, tokens, 3, &[2, 4], &d)?;
    bits.push(attn.o_input.to_bits()?);
    bits.push(attention_direction.to_bits()?);
    Ok(bits)
}

#[test]
fn qwen4_cpu_probe_mode_and_checkpoint_interval_are_bit_exact() -> Result<()> {
    let file = TmpPath::new("qwen4-cpu-exact", "model.gguf");
    tiny_qwen4::write_dense(&file, 4)?;
    let mut model = load(&file, Device::Cpu, &Default::default())?;
    let tokens = [1, 8, 5, 13, 21, 9];
    let mask = [false, true, true, true, true, true];
    let exact_probes = qwen4_probe_bits(&model, &tokens)?;
    model.exec_mode = rustymetal::ExecMode::Fast;
    assert_eq!(qwen4_probe_bits(&model, &tokens)?, exact_probes);
    model.exec_mode = rustymetal::ExecMode::Exact;
    let cfg = LoraConfig {
        r: 2, alpha: 4.0, dropout: 0.125, routed_experts: Some(vec![0, 2]),
        target_modules: LoraConfig::parse_targets("routed-experts")?, ..Default::default()
    };
    LoraAdapter::new(&model, cfg)?.install_into(&mut model)?;
    LoraTrainer::new(&model, 0.001, 0.0)?.step(&mut model, &tokens, &mask)?;
    let uncheckpointed = loss_and_gradient_bits(&model, &tokens, &mask)?;
    model.checkpoint_every = 1;
    assert_eq!(loss_and_gradient_bits(&model, &tokens, &mask)?, uncheckpointed);
    Ok(())
}

fn loss_and_gradient_bits(model: &LlamaModel, tokens: &[u32], mask: &[bool]) -> Result<(Vec<u32>, Vec<Vec<u32>>)> {
    let adapter = model.adapter.as_ref().ok_or_else(|| rustymetal::Error::Internal("missing test adapter".into()))?;
    let (loss, gradients) = rustymetal::grad::value_and_grad(
        |_| rustymetal::lora::loss_with_dropout(model, tokens, mask, 2, 0),
        &adapter.params(),
    )?;
    Ok((loss.to_bits()?, gradients.iter().map(Array::to_bits).collect::<Result<Vec<_>>>()?))
}

#[test]
fn qwen4_f32_locators_match_finite_differences_and_protect_readout() -> Result<()> {
    use rustymetal::qwen4::{probe_attention_pullback, probe_ffn_pullback, probe_hidden_states, probe_mlp_activations};
    use rustymetal::wsp::{TensorTarget, locate_qwen4_attention_heads, locate_qwen4_expert_columns};
    let file = TmpPath::new("qwen4-f32-slope", "model.gguf");
    tiny_qwen4::write_dense_f32(&file)?;
    let mut model = load(&file, Device::Cpu, &Default::default())?;
    let layer = 3;
    let tokens = [1, 8, 5, 13, 21, 9];
    let (neg, pos) = ([2], [4]);
    let direction: Vec<_> = tiny_qwen4::det_vec(91, model.config.hidden_size, 0.5).into_iter().map(f64::from).collect();
    let protected: Vec<_> = tiny_qwen4::det_vec(47, direction.len(), 0.5).into_iter().map(f64::from).collect();
    let neg_tap = probe_mlp_activations(&model, &tokens, &[layer], Some(&neg), 1)?;
    let pos_tap = probe_mlp_activations(&model, &tokens, &[layer], Some(&pos), 1)?;
    let neg_dir = probe_ffn_pullback(&model, &tokens, layer, &neg, &direction)?;
    let pos_dir = probe_ffn_pullback(&model, &tokens, layer, &pos, &direction)?;
    assert_eq!(neg_dir.dtype(), Dtype::F32);
    let mut expert_scores = Vec::new();
    for expert in 0..4 {
        expert_scores.extend(locate_qwen4_expert_columns(
            &model, layer, expert, (&neg_tap[0], &neg_dir), (&pos_tap[0], &pos_dir), 1,
        )?);
    }
    let top = expert_scores.iter().max_by(|a, b| a.score.total_cmp(&b.score)).unwrap();
    let expert = top.expert.unwrap();
    let (neg_attn, neg_adir) = probe_attention_pullback(&model, &tokens, layer, &neg, &direction)?;
    let (pos_attn, pos_adir) = probe_attention_pullback(&model, &tokens, layer, &pos, &direction)?;
    let scores = locate_qwen4_attention_heads(&model, layer, (&neg_attn, &neg_adir), (&pos_attn, &pos_adir))?;
    let head = &scores[0];

    let MlpActivationKind::Moe { idx, expert_act, .. } = &neg_tap[0].kind else { panic!("expected MoE") };
    let id = idx.to_bits()?[0] as usize;
    let key = expert_act.to_vec()?;
    let col = key[..expert_act.shape()[2]].iter().enumerate()
        .max_by(|(_, a), (_, b)| a.abs().total_cmp(&b.abs())).unwrap().0;
    let protected_dir = probe_ffn_pullback(&model, &tokens, layer, &neg, &protected)?;
    let protected_dir: Vec<_> = protected_dir.to_vec()?.into_iter().map(f64::from).collect();
    let raw_dir: Vec<_> = neg_dir.to_vec()?.into_iter().map(f64::from).collect();

    rustymetal::wsp::detach_mapped_float_wsp_targets_for(&mut model, Some(&[layer]), true, true)?;
    let mut session = WeightEditSession::new(&model)?;
    session.set_allow_routed_experts(true);
    session.seed_protected_ffn_direction(layer, &protected_dir)?;
    let delta = session.project_candidate(layer, TensorTarget::ExpertDown(id), &raw_dir)?;
    let readout = |model: &LlamaModel, pos: &[usize], direction: &[f64]| -> Result<f64> {
        let h = probe_hidden_states(model, &tokens, &[layer], Some(pos))?[0].to_vec()?;
        Ok(h.iter().zip(direction).map(|(&h, &d)| f64::from(h) * d).sum())
    };
    let eps = 0.002_f32;
    let mut slope = |op: &dyn Fn(f32) -> EditOp, positive: Option<&[usize]>, direction: &[f64]| -> Result<f64> {
        let mut values = [0.0; 2];
        for (value, e) in values.iter_mut().zip([eps, -eps]) {
            session.snapshot();
            session.apply(&mut model, &op(e))?;
            *value = readout(&model, &neg, direction)?;
            if let Some(pos) = positive {
                *value -= readout(&model, pos, direction)?;
            }
            session.rollback(&mut model)?;
        }
        Ok((values[0] - values[1]) / (2.0 * f64::from(eps)))
    };
    let expert_slope = slope(&|e| EditOp::ScaleExpertColumns {
        layer, target: ExpertTarget::MoeDown, expert, cols: vec![top.col], scale: 1.0 + e,
    }, Some(&pos), &direction)?;
    let head_slope = slope(&|e| EditOp::ScaleAttentionHead { layer, head: head.head, scale: 1.0 + e },
        Some(&pos), &direction)?;
    let unprotected_slope = slope(&|e| EditOp::AddExpertLowRank {
        layer, target: ExpertTarget::MoeDown, expert: id, cols: Some(vec![col as u32]), rank: 1,
        u_f64: raw_dir.clone(), v_f64: vec![f64::from(e)],
    }, None, &protected)?;
    let protected_slope = slope(&|e| EditOp::AddExpertLowRank {
        layer, target: ExpertTarget::MoeDown, expert: id, cols: Some(vec![col as u32]), rank: 1,
        u_f64: delta.clone(), v_f64: vec![f64::from(e)],
    }, None, &protected)?;
    for (found, want) in [(expert_slope, top.score), (head_slope, head.score)] {
        let tolerance = 5e-4 + 0.01 * want.abs();
        assert!(want > 5e-3 && (found - want).abs() < tolerance, "directional slope {found}, VJP {want}");
    }
    assert!(unprotected_slope.abs() > 2e-3, "unprotected slope {unprotected_slope}");
    assert!(protected_slope.abs() < 5e-4, "protected slope {protected_slope}");
    let dot: f64 = delta.iter().zip(&protected_dir).map(|(a, b)| a * b).sum();
    assert!(dot.abs() < 1e-12, "projected direction dot pulled-back protection {dot}");
    Ok(())
}

#[test]
fn qwen4_routed_wsp_preserves_trunk_and_rolls_back_ple() -> Result<()> {
    let file = TmpPath::new("qwen4-dense-wsp", "model.gguf");
    tiny_qwen4::write_dense(&file, 4)?;
    let mut opts = OffloadOptions { mode: OffloadMode::Engram, ..Default::default() };
    opts.push_ple_shard(file.to_path_buf());
    let mut model = load(&file, Device::Gpu, &opts)?;
    let baseline = load(&file, Device::Gpu, &Default::default())?;
    assert!(model.w0_identity().is_some_and(|w| w.ple_identity.is_some()));
    assert_eq!(model.w0_identity().map(|w| &w.w0_sha256), baseline.w0_identity().map(|w| &w.w0_sha256));
    let tokens = [1, 8, 5, 13, 21, 9];
    let hidden_base = model.hidden_states(&tokens)?.to_bits()?;
    let table = rustymetal::wsp::resolve_ple_table(&model, 0)?;
    assert!(table.is_streamed());
    let sha = table.shard_header_sha256().unwrap_or_default().to_string();
    assert_eq!(table.mapped_bytes() + table.host_owned_bytes(), 0);
    let embed = embed_bits(&model)?;
    let before = down(&model, 3).to_bits()?;
    let frozen_sha = frozen_weight_sha(&model, &before)?;
    rustymetal::wsp::detach_mapped_float_wsp_targets_for(&mut model, Some(&[3]), false, true)?;
    let mut session = WeightEditSession::new(&model)?;
    session.set_routed_experts_only(true);
    session.snapshot();
    let refused = session.apply(&mut model, &EditOp::ScaleColumns { layer: 3, target: ColumnTarget::AttnOut, cols: vec![0], scale: 0.5 });
    assert!(matches!(refused, Err(rustymetal::Error::InvalidArgument(s)) if s == "wsp: --targets routed-experts forbids frozen trunk target AttnOut"));
    session.apply(&mut model, &EditOp::ScaleExpertColumns { layer: 3, target: ExpertTarget::MoeDown, expert: 0, cols: vec![0], scale: 0.5 })?;
    let edited = down(&model, 3).to_bits()?;
    assert_ne!(edited, before);
    assert_eq!(frozen_weight_sha(&model, &edited)?, frozen_sha);
    session.snapshot();
    session.apply(&mut model, &EditOp::DampPleRows { table_id: 0, rows: vec![1], scale_f32_bits: 0.5f32.to_bits(), ple_shard_sha256: sha })?;
    session.rollback(&mut model)?;
    assert_ne!(down(&model, 3).to_bits()?, before);
    session.rollback(&mut model)?;
    assert_eq!(down(&model, 3).to_bits()?, before);
    assert_eq!(embed_bits(&model)?, embed);
    assert_eq!(frozen_weight_sha(&model, &before)?, frozen_sha);
    assert_eq!(model.hidden_states(&tokens)?.to_bits()?, hidden_base);
    Ok(())
}

#[test]
fn qwen4_session_replay_checks_bound_ple_and_applies_json_overlay() -> Result<()> {
    use rustymetal::gguf::{GgmlType, Value};
    use rustymetal::gguf_write::{GgufWriter, TensorSpec};
    let work = TmpPath::dir("qwen4-session-ple", "work");
    let base = work.join("base.gguf");
    let external_ple = work.join("external.gguf");
    let state = work.join("session.json");
    tiny_qwen4::write_dense(&base, 4)?;
    let file = std::fs::File::create(&external_ple).unwrap();
    let mut writer = GgufWriter::new(file, &[("general.name".into(), Value::String("external PLE".into()))], vec![
        TensorSpec { name: "per_layer_token_embd.weight".into(), ty: GgmlType::BF16, dims: vec![32, 128] },
    ])?;
    writer.write_tensor(&vec![0; 32 * 128 * 2])?;
    writer.finish()?;

    let mut original = load(&base, Device::Cpu, &Default::default())?;
    let want = rustymetal::wsp::ple_identity_of_model(&original).unwrap().shard_header_sha256;
    assert_eq!(original.w0_identity().unwrap().ple_identity.as_deref(), Some(want.as_str()));
    let mut session = WeightEditSession::new(&original)?;
    session.set_routed_experts_only(true);
    session.apply(&mut original, &EditOp::ScaleExpertColumns {
        layer: 3, target: ExpertTarget::MoeDown, expert: 0, cols: vec![0], scale: 0.5,
    })?;
    session.save_state(&original, &state)?;

    let opts = OffloadOptions { mode: OffloadMode::None, ple_shard: Some(external_ple), ..Default::default() };
    let mut wrong = load(&base, Device::Cpu, &opts)?;
    let got = rustymetal::wsp::ple_identity_of_model(&wrong).unwrap().shard_header_sha256;
    assert_ne!(want, got);
    assert_eq!(wrong.w0_identity().unwrap().ple_identity.as_deref(), Some(got.as_str()));
    assert_eq!(wrong.w0_identity().unwrap().w0_sha256, original.w0_identity().unwrap().w0_sha256);
    let old_bits = down(&wrong, 3).to_bits()?;
    let expected = format!("WSP PLE shard identity mismatch (expected {want}, got {got})");
    assert!(matches!(WeightEditSession::load_routed_experts_only_state(&mut wrong, &state),
        Err(rustymetal::Error::InvalidArgument(s)) if s == expected));
    assert!(matches!(rustymetal::wsp::apply_wsp_routed_experts_only_patch(&mut wrong, &base, &state),
        Err(rustymetal::Error::InvalidArgument(s)) if s == expected));
    assert_eq!(down(&wrong, 3).to_bits()?, old_bits);

    let mut replay = load(&base, Device::Cpu, &Default::default())?;
    let report = rustymetal::wsp::apply_wsp_routed_experts_only_patch(&mut replay, &base, &state)?;
    assert!(report.from_session_state);
    assert_eq!(report.ops_applied, 1);
    assert_eq!(down(&replay, 3).to_bits()?, down(&original, 3).to_bits()?);
    let spans = work.join("spans.jsonl");
    std::fs::write(&spans, r#"{"prompt_tokens":[1,8,5,13,21,9],"neg_span":[2,4],"pos_span":[4,6]}"#).unwrap();
    let probe = || {
        let mut command = std::process::Command::new(env!("CARGO_BIN_EXE_rustymetal"));
        command.args(["wsp", "probe-depth", "--cpu", "--allow-routed-experts", "--layers", "3", "--model"])
            .arg(&base).arg("--spans").arg(&spans).arg("--wsp-patch").arg(&state);
        command
    };
    assert_success(probe().output().unwrap());
    let refused = probe().arg("--ple").arg(opts.ple_shard.as_ref().unwrap()).output().unwrap();
    assert!(!refused.status.success());
    assert!(String::from_utf8_lossy(&refused.stderr).contains(&expected));
    Ok(())
}

#[test]
fn qwen4_routed_peft_round_trip_and_fast_inference() -> Result<()> {
    let work = TmpPath::dir("qwen4-routed-peft", "work");
    let base = work.join("base.gguf");
    let peft = work.join("peft");
    tiny_qwen4::write_dense(&base, 4)?;
    let mut model = load(&base, Device::Cpu, &Default::default())?;
    let config = LoraConfig {
        r: 2, alpha: 4.0, routed_experts: Some(vec![0, 2]),
        target_modules: LoraConfig::parse_targets("routed-experts")?, ..Default::default()
    };
    LoraAdapter::new(&model, config)?.install_into(&mut model)?;
    let mut trainer = LoraTrainer::new(&model, 0.001, 0.0)?;
    trainer.step(&mut model, &[1, 8, 5, 13], &[false, true, true, true])?;
    let adapter = model.adapter.as_ref().unwrap();
    adapter.save_peft(&peft)?;
    let bits = |ad: &LoraAdapter| ad.params().iter().map(Array::to_bits).collect::<Result<Vec<_>>>();
    let mut loaded = load(&base, Device::Cpu, &Default::default())?;
    loaded.exec_mode = rustymetal::ExecMode::Fast;
    let from_disk = LoraAdapter::load(&peft, &loaded)?;
    assert_eq!(bits(adapter)?, bits(&from_disk)?);
    LoraAdapter::load_into(&peft, &mut loaded)?;
    assert_eq!(bits(adapter)?, bits(loaded.adapter.as_ref().unwrap())?);
    assert!(matches!(LoraTrainer::new(&loaded, 0.001, 0.0),
        Err(rustymetal::Error::InvalidArgument(s)) if s == "lora-train: Qwen4 --targets routed-experts requires ExecMode::Exact"));
    assert!(matches!(rustymetal::dpo::DpoTrainer::new(&loaded, Default::default(), 0.001, 0.0),
        Err(rustymetal::Error::Unsupported(s)) if s == "DPO training does not support routed-experts adapters"));
    LoraAdapter::merge_attached(&mut loaded, None)?;
    let mut exact = load(&base, Device::Cpu, &Default::default())?;
    adapter.merge_into(&mut exact, None)?;
    assert_eq!(down(&loaded, 3).to_bits()?, down(&exact, 3).to_bits()?);
    Ok(())
}

#[test]
fn qwen4_checkpointed_routed_lora_zero_ulp_and_merge_oracle() -> Result<()> {
    let file = TmpPath::new("qwen4-dense-lora", "model.gguf");
    tiny_qwen4::write_dense(&file, 4)?;
    let mut expected = None;
    for device in [Device::Cpu, Device::Gpu] {
        let mut model = load(&file, device, &Default::default())?;
        let cfg = LoraConfig {
            r: 2, alpha: 4.0, dropout: 0.125, target_modules: LoraConfig::parse_targets("routed-experts")?,
            routed_experts: Some(vec![0, 2]), ..Default::default()
        };
        assert!(estimate_memory(&model, &cfg, 0).is_err());
        model.exec_mode = rustymetal::ExecMode::Fast;
        assert!(matches!(LoraAdapter::new(&model, cfg.clone()), Err(rustymetal::Error::InvalidArgument(s)) if
            s == "lora-train: Qwen4 --targets routed-experts requires ExecMode::Exact"));
        model.exec_mode = rustymetal::ExecMode::Exact;
        let adapter = LoraAdapter::new(&model, cfg)?;
        adapter.install_into(&mut model)?;
        model.checkpoint_every = 1;
        let mut trainer = LoraTrainer::new(&model, 0.001, 0.01)?;
        let tokens = [1, 8, 5, 13, 21, 9];
        let mask = [false, true, true, true, true, true];
        trainer.step(&mut model, &tokens, &mask)?;
        trainer.step(&mut model, &tokens, &mask)?;
        let ad = model.adapter.as_ref().ok_or_else(|| rustymetal::Error::Internal("missing adapter".into()))?;
        let bits: Vec<_> = ad.params().iter().map(Array::to_bits).collect::<Result<_>>()?;
        for arr in &bits {
            let stride = arr.len() / 4;
            for e in [1, 3] {
                assert!(arr[e * stride..(e + 1) * stride].iter().all(|&b| b == 0));
            }
        }
        let (loss_bits, gradient_bits) = loss_and_gradient_bits(&model, &tokens, &mask)?;
        model.checkpoint_every = 0;
        assert_eq!(loss_and_gradient_bits(&model, &tokens, &mask)?, (loss_bits.clone(), gradient_bits.clone()));
        assert!(gradient_bits.iter().flatten().any(|&bits| bits & 0x7fff_ffff != 0));
        let result = (bits, loss_bits, gradient_bits);
        if let Some(cpu) = &expected {
            assert_eq!(cpu, &result);
        } else {
            expected = Some(result);
        }
        let down_lora = ad.get(0, Module::Down).ok_or_else(|| rustymetal::Error::Internal("missing down adapter".into()))?;
        let a = down_lora.a.to_vec()?;
        let b = down_lora.b.to_vec()?;
        let base = down(&model, 0);
        let &[experts, out, input] = base.shape() else { panic!("expected packed weight") };
        let base = base.try_astype(Dtype::F32)?.to_vec()?;
        let mut oracle = Vec::with_capacity(base.len());
        for e in 0..experts {
            for row in 0..out {
                for col in 0..input {
                    let old = base[(e * out + row) * input + col];
                    let mut ba = 0.0;
                    for k in 0..2 {
                        ba = ops::fma(b[(e * out + row) * 2 + k], a[(e * 2 + k) * input + col], ba);
                    }
                    let weight = if e == 0 || e == 2 { ops::add(old, ops::mul(ba, 2.0)) } else { old };
                    oracle.push(Dtype::BF16.store(weight));
                }
            }
        }
        let mut other = load(&file, device, &Default::default())?;
        assert!(matches!(ad.merge_into(&mut other, Some(Dtype::F32)), Err(rustymetal::Error::Unsupported(s)) if s == "LoRA merge_into with target_dtype conversion is not supported on Qwen4 models (pass target_dtype = None)"));
        let mut invalid = ad.clone();
        let mut params = invalid.params();
        params[0] = Array::scalar(1.0, device)?.try_broadcast_to(params[0].shape())?.try_contiguous()?;
        invalid.set_params(params)?;
        assert!(matches!(invalid.merge_into(&mut other, None), Err(rustymetal::Error::Internal(s)) if
            s == "lora: unselected expert 1 has non-zero adapter delta; refusing merge"));
        ad.merge_into(&mut other, None)?;
        LoraAdapter::merge_attached(&mut model, None)?;
        assert_eq!(down(&model, 0).to_bits()?, oracle);
        assert_eq!(down(&other, 0).to_bits()?, oracle);
    }
    Ok(())
}

#[test]
fn qwen4_activation_checkpoint_refuses_flash_steering_and_media() -> Result<()> {
    use rustymetal::steer::{PositionTarget, ResidualSteer};
    let file = TmpPath::new("qwen4-checkpoint-refusal", "model.gguf");
    tiny_qwen4::write_dense(&file, 4)?;
    let mut model = load(&file, Device::Cpu, &Default::default())?;
    let cfg = LoraConfig {
        r: 2, target_modules: LoraConfig::parse_targets("routed-experts")?,
        routed_experts: Some(vec![0]), ..Default::default()
    };
    LoraAdapter::new(&model, cfg)?.install_into(&mut model)?;
    model.checkpoint_every = 1;
    let params = model.adapter.as_ref().unwrap().params();
    let traced = |model: &LlamaModel, tokens: &[u32]| {
        rustymetal::grad::value_and_grad(
            |_| model.hidden_states(tokens)?.try_reshape(&[tokens.len() * model.config.hidden_size])?.try_sum(0),
            &params,
        )
    };
    model.attn_impl = rustymetal::AttnImpl::Flash;
    assert!(matches!(traced(&model, &[1, 2]), Err(rustymetal::Error::Unsupported(s)) if
        s == "Qwen4 lightning-indexer sparse attention (QSA) uses its own sparse block mask and does not support AttnImpl::Flash"));
    model.attn_impl = rustymetal::AttnImpl::Exact;
    let dir = Array::from_slice(&vec![1.0; model.config.hidden_size], &[model.config.hidden_size], Device::Cpu)?;
    model.steer = Some(ResidualSteer::add_direction(0, PositionTarget::All, dir, 1.0)?);
    assert!(matches!(traced(&model, &[1, 2]), Err(rustymetal::Error::Unsupported(s)) if
        s == "residual steering on Qwen4 multi-stream hyper-connection models is not supported"));
    model.steer = None;
    assert!(matches!(traced(&model, &[1, 1 << 31]), Err(rustymetal::Error::Unsupported(s)) if
        s == "cacheless Qwen4 does not support media tokens"));
    Ok(())
}

fn cli(args: &[&std::ffi::OsStr]) -> std::process::Output {
    std::process::Command::new(env!("CARGO_BIN_EXE_rustymetal"))
        .args(args).output().unwrap_or_else(|e| panic!("start rustymetal: {e}"))
}

fn assert_success(out: std::process::Output) {
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
}

#[test]
fn qwen4_quantized_experts_and_media_refuse_with_pinned_errors() -> Result<()> {
    let file = TmpPath::new("qwen4-quant-refusal", "model.gguf");
    tiny_qwen4::write(&file, &[])?;
    let model = load(&file, Device::Cpu, &Default::default())?;
    assert!(matches!(WeightEditSession::new(&model), Err(rustymetal::Error::Unsupported(s)) if
        s == "wsp: Qwen4 routed-expert edit requires dense float experts (bf16/f16/f32); layer 0 is quantised or offloaded"));
    let image_token = 1 << 31;
    assert!(matches!(rustymetal::qwen4::probe_hidden_states(&model, &[image_token], &[0], None),
        Err(rustymetal::Error::Unsupported(s)) if s == "wsp probes are not supported on Qwen4 inputs with image tokens"));
    Ok(())
}

#[test]
fn qwen4_routed_patch_refuses_tampered_w0_before_any_edit() -> Result<()> {
    let work = TmpPath::dir("qwen4-patch-w0", "work");
    let base = work.join("base.gguf");
    let state = work.join("session.json");
    let tampered = work.join("tampered.json");
    tiny_qwen4::write_dense(&base, 4)?;
    let mut edited = load(&base, Device::Cpu, &Default::default())?;
    let w0 = edited.w0_identity().unwrap().w0_sha256.clone();
    let replacement = if w0.starts_with('0') { "1" } else { "0" };
    let wrong_w0 = format!("{replacement}{}", &w0[1..]);

    let mut session = WeightEditSession::new(&edited)?;
    session.set_routed_experts_only(true);
    session.apply(
        &mut edited,
        &EditOp::ScaleExpertColumns {
            layer: 3,
            target: ExpertTarget::MoeDown,
            expert: 2,
            cols: vec![0],
            scale: 0.5,
        },
    )?;
    session.save_state(&edited, &state)?;
    let json = std::fs::read_to_string(&state).unwrap();
    let key = format!("\"w0_sha256\":\"{w0}\"");
    assert_eq!(json.matches(&key).count(), 1);
    std::fs::write(
        &tampered,
        json.replace(&key, &format!("\"w0_sha256\":\"{wrong_w0}\"")),
    )
    .unwrap();

    let mut target = load(&base, Device::Cpu, &Default::default())?;
    let before = down(&target, 3).to_bits()?;
    let epoch = target.wsp_edit_epoch();
    let err = format!(
        "WSP model identity mismatch: state expects W0 digest {wrong_w0}, loaded model has {w0}"
    );
    assert!(
        matches!(rustymetal::wsp::apply_wsp_routed_experts_only_patch(&mut target, &base, &tampered),
        Err(rustymetal::Error::InvalidArgument(message)) if message == err)
    );
    assert_eq!(down(&target, 3).to_bits()?, before);
    assert_eq!(target.wsp_edit_epoch(), epoch);
    assert_eq!(target.wsp_patch_digest(), None);
    assert!(!target.wsp_mutated());
    let restored =
        rustymetal::wsp::apply_wsp_routed_experts_only_patch(&mut target, &base, &state)?;
    assert_eq!(restored.ops_applied, 1);
    let after = down(&target, 3).to_bits()?;
    assert_ne!(after, before);
    assert_eq!(after, down(&edited, 3).to_bits()?);
    Ok(())
}
