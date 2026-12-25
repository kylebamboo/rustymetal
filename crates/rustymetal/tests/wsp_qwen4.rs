//! Tiny synthetic dense Qwen4 end-to-end probes, edits, and expert LoRA.
#[path = "support/tiny_qwen4.rs"]
mod tiny_qwen4;
#[path = "support/tmp_path.rs"]
mod tmp_path;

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
fn qwen4_exact_probes_and_pullback_gpu_cpu_zero_ulp() -> Result<()> {
    let file = TmpPath::new("qwen4-dense-probes", "model.gguf");
    tiny_qwen4::write_dense(&file, 4)?;
    let tokens = [1, 8, 5, 13, 21, 9];
    let mut expected = None;
    for device in [Device::Cpu, Device::Gpu] {
        let model = load(&file, device, &Default::default())?;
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
        let taps = rustymetal::qwen4::probe_mlp_activations(&model, &tokens, &[1, 3], Some(&[2, 4]), 1)?;
        let mut bits = vec![h[0].to_bits()?];
        for tap in taps {
            let MlpActivationKind::Moe { idx, weights, expert_act, shared_act: Some(shared), .. } = tap.kind else {
                panic!("expected routed and gated shared activation");
            };
            bits.extend([idx.to_bits()?, weights.to_bits()?, expert_act.to_bits()?, shared.to_bits()?]);
        }
        let d = vec![0.125; model.config.hidden_size];
        let pulled = rustymetal::qwen4::probe_ffn_pullback(&model, &tokens, 3, &[2, 4], &d)?;
        assert_ne!(pulled.try_slice(0, 0, 1)?.to_bits()?, pulled.try_slice(0, 1, 2)?.to_bits()?);
        bits.push(pulled.to_bits()?);
        let (attn, attention_direction) = rustymetal::qwen4::probe_attention_pullback(&model, &tokens, 3, &[2, 4], &d)?;
        bits.push(attn.o_input.to_bits()?);
        bits.push(attention_direction.to_bits()?);
        if let Some(cpu) = &expected {
            assert_eq!(cpu, &bits);
        } else {
            expected = Some(bits);
        }
    }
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
        let hidden = model.hidden_states(&tokens)?;
        let seed = Array::scalar(1.0, device)?.try_astype(hidden.dtype())?.try_broadcast_to(hidden.shape())?;
        let (_, gradients) = rustymetal::grad::vjp(
            |_| Ok(vec![model.hidden_states(&tokens)?]), &ad.params(), &[seed],
        )?;
        let gradient_bits = gradients.iter().map(Array::to_bits).collect::<Result<Vec<_>>>()?;
        assert!(gradient_bits.iter().flatten().any(|&bits| bits & 0x7fff_ffff != 0));
        if let Some(cpu) = &expected {
            assert_eq!(cpu, &(bits, gradient_bits));
        } else {
            expected = Some((bits, gradient_bits));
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

fn cli(args: &[&std::ffi::OsStr]) -> std::process::Output {
    std::process::Command::new(env!("CARGO_BIN_EXE_rustymetal"))
        .args(args).output().unwrap_or_else(|e| panic!("start rustymetal: {e}"))
}

fn assert_success(out: std::process::Output) {
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
}

#[test]
fn qwen4_wsp_cli_build_cov_unlearn_implant_and_ple_state() {
    use std::ffi::OsStr;
    let work = TmpPath::dir("qwen4-wsp-cli", "work");
    let model = work.join("base.gguf");
    tiny_qwen4::write_dense(&model, 4).unwrap();
    let spans = work.join("spans.jsonl");
    let axioms = work.join("axioms.jsonl");
    let cov = work.join("base.cov");
    let corpus = work.join("retain.txt");
    let state = work.join("session.json");
    let unlearn_out = work.join("unlearn");
    let implant_out = work.join("implant");
    std::fs::write(&spans, r#"{"prompt_tokens":[1,2,5,4,8,7,9],"neg_span":[2,4],"pos_span":[4,7]}"#).unwrap();
    let delta: Vec<_> = (0..64).map(|i| format!("\"{:016x}\"", (i as f64 * 1e-6).to_bits())).collect();
    std::fs::write(&axioms, format!(
        r#"{{"prompt_tokens":[1,2,5,4,8,7,9],"key_pos":4,"target_prompt_tokens":[1,2,5,4,8,7,9],"target_pos":4,"layer":3,"v_delta_f64_bits_hex":[{}]}}"#,
        delta.join(","),
    )).unwrap();
    std::fs::write(&corpus, "abcdefghijklmnopqrstuvwxyzabcdefghijklmnopqrstuvw").unwrap();

    let mk = |flags: &[(&str, &Path)], words: &[&str]| {
        let mut args: Vec<&OsStr> = words.iter().map(OsStr::new).collect();
        args.extend([OsStr::new("--model"), model.as_os_str(), OsStr::new("--ple"), model.as_os_str(),
            OsStr::new("--offload"), OsStr::new("engram")]);
        for &(flag, path) in flags {
            args.extend([OsStr::new(flag), path.as_os_str()]);
        }
        cli(&args)
    };
    assert_success(mk(
        &[("--corpus", &corpus), ("--save-cov", &cov)],
        &["wsp", "build-cov", "--target", "moe", "--layers", "3", "--layer-chunk", "1"],
    ));
    assert_success(mk(
        &[("--forget-spans", &spans), ("--retain-spans", &spans), ("--retain-corpus", &corpus),
            ("--load-cov", &cov), ("--session-state", &state), ("--out", &unlearn_out)],
        &["wsp", "unlearn", "--targets", "routed-experts", "--layer-range", "3..4",
            "--top-cols", "4", "--ple-damp", "0.5", "--max-kl", "1.0"],
    ));
    assert_success(mk(
        &[("--axioms", &axioms), ("--load-cov", &cov), ("--session-state", &state), ("--out", &implant_out)],
        &["wsp", "implant", "--targets", "routed-experts", "--top-cols", "4", "--max-kl", "1.0"],
    ));
    for (dir, expected) in [(&unlearn_out, "ple_rows_damped"), (&implant_out, "accepted")] {
        let json = rustymetal::json::parse_bytes(&std::fs::read(dir.join("edits.json")).unwrap()).unwrap();
        assert!(json.get(expected).is_some());
    }
    assert!(state.is_file());
}

#[test]
fn qwen4_lora_cli_routed_expert_flags_preflight_and_refusals() {
    use std::ffi::OsStr;
    let work = TmpPath::dir("qwen4-lora-cli", "work");
    let model = work.join("base.gguf");
    tiny_qwen4::write_dense(&model, 4).unwrap();
    let data = work.join("train.jsonl");
    std::fs::write(&data, r#"{"prompt":"abc","response":"def"}"#).unwrap();
    let mask = work.join("mask.json");
    std::fs::write(&mask, "[1,0,1,0]").unwrap();
    let out = work.join("lora");

    let run = |words: &[&str], files: &[(&str, &Path)]| {
        let mut args: Vec<&OsStr> = words.iter().map(OsStr::new).collect();
        args.push(model.as_os_str());
        for &(flag, path) in files {
            args.extend([OsStr::new(flag), path.as_os_str()]);
        }
        cli(&args)
    };
    assert_success(run(
        &["lora-train", "--targets", "routed-experts", "--experts", "0,2", "--grad-checkpoint", "1",
            "--preflight-only", "--raw", "--no-append-eos", "--offload", "none"],
        &[("--data", &data), ("--ple", &model)],
    ));
    assert_success(run(
        &["lora-train", "--targets", "routed-experts", "--grad-checkpoint", "--raw", "--no-append-eos",
            "--steps", "1", "--rank", "2", "--offload", "engram"],
        &[("--data", &data), ("--expert-mask", &mask), ("--ple", &model), ("--out", &out)],
    ));
    assert_success(run(
        &["lora-merge", "--offload", "engram"], &[("--adapter", &out), ("--ple", &model)],
    ));

    let refused_merge = run(
        &["lora-merge", "--dtype", "bf16"], &[("--adapter", &out)],
    );
    assert_eq!(refused_merge.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&refused_merge.stderr)
        .contains("LoRA merge_into with target_dtype conversion is not supported on Qwen4 models (pass target_dtype = None)"));

    for (flags, msg) in [
        (&["--targets", "routed-experts+attn"][..], "lora-train: --targets routed-experts cannot combine with other targets or trunk modules (routed-experts+attn)"),
        (&["--targets", "routed-experts", "--train-norms"], "lora-train: --targets routed-experts forbids --train-norms, --train-lm-head, and --modules-to-save"),
        (&["--targets", "routed-experts", "--checkpoint-every", "0"], "lora-train: Qwen4 requires a positive checkpoint interval"),
    ] {
        let mut args = vec!["lora-train", "--raw", "--no-append-eos", "--preflight-only"];
        args.extend(flags);
        let result = run(&args, &[("--data", &data)]);
        assert_eq!(result.status.code(), Some(2), "{}", String::from_utf8_lossy(&result.stderr));
        assert!(String::from_utf8_lossy(&result.stderr).contains(msg));
    }
    let over = run(&[
        "lora-train", "--preflight-only", "--raw", "--no-append-eos",
        "--targets", "routed-experts", "--grad-checkpoint", "--rank", "100000000",
    ], &[("--data", &data)]);
    assert_eq!(over.status.code(), Some(2), "{}", String::from_utf8_lossy(&over.stderr));
    assert!(String::from_utf8_lossy(&over.stderr).contains("exceeds 84.00 GiB"));
    let result = run(&["lora-train", "--preflight-only"], &[("--save-merged", &out)]);
    assert_eq!(result.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&result.stderr).contains("--save-merged requires a dense safetensors model directory (not a .gguf file)"));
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
fn qwen4_large_ple_header_refuses_resident_before_reading_payload() -> Result<()> {
    use rustymetal::{gguf::GgmlType, gguf_write::{TensorSpec, header_bytes}};
    use std::io::Write;
    let base = TmpPath::new("qwen4-ple-limit", "model.gguf");
    tiny_qwen4::write_dense(&base, 4)?;
    let ple = TmpPath::new("qwen4-ple-limit", "ple.gguf");
    let (header, layout) = header_bytes(&[], &[TensorSpec {
        name: "per_layer_token_embd.weight".into(), ty: GgmlType::BF16, dims: vec![32, (1 << 27) + 1],
    }])?;
    let mut f = std::fs::File::create(&ple).unwrap();
    f.write_all(&header).unwrap();
    let bytes = layout[0].1;
    f.set_len((header.len() + bytes) as u64).unwrap();
    drop(f);
    let opts = OffloadOptions { mode: OffloadMode::None, ple_shard: Some(ple.to_path_buf()), ..Default::default() };
    let err = load(&base, Device::Cpu, &opts);
    assert!(matches!(err, Err(rustymetal::Error::Unsupported(s)) if
        s == format!("wsp: Qwen4 PLE ({bytes} B) requires StreamedPleStore (--offload engram)")));
    let output = base.with_extension("cov");
    let flags: Vec<&std::ffi::OsStr> = ["wsp", "build-cov", "--cpu", "--offload", "none", "--model"]
        .iter().map(std::ffi::OsStr::new)
        .chain([base.as_os_str(), std::ffi::OsStr::new("--ple"), ple.as_os_str(),
            std::ffi::OsStr::new("--corpus"), base.as_os_str(),
            std::ffi::OsStr::new("--save-cov"), output.as_os_str()])
        .collect();
    let refused = cli(&flags);
    assert_eq!(refused.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&refused.stderr).contains(
        &format!("wsp: Qwen4 PLE ({bytes} B) requires StreamedPleStore (--offload engram)"),
    ));
    assert!(!output.exists());
    Ok(())
}
