use super::*;
use rustymetal::json;
use rustymetal::mtp::{encode_rmvf, pruned_head_tokenizer_sha256};

#[path = "../../../../../tests/deepseek2/fixture.rs"]
mod fixture;
use crate::tmp_path;

fn evaluator(model: LlamaModel, path: &Path) -> rustymetal::Result<LiveModelEvaluator> {
    let tok = Tokenizer::from_json(&json::parse(
        r#"{"pre_tokenizer":{"type":"ByteLevel"},"decoder":{"type":"ByteLevel"},"model":{"type":"BPE","vocab":{"a":0,"b":1},"merges":[]}}"#,
    )?)?;
    Ok(LiveModelEvaluator {
        model,
        tok,
        model_path: path.into(),
        ctx_len: 512,
        decode_steps: 8,
        metric_profile: ServeProfile::Code,
        panel_tokens: vec![2, 3, 4, 5],
        long_ctx: false,
        watchdog_limits: WatchdogLimits::default(),
    })
}

#[test]
fn live_tune_batches_two_decode_slots_with_independent_caches() -> rustymetal::Result<()> {
    let bytes = fixture::build_synthetic_deepseek2_mtp_gguf("deepseek2", 1, true, false, 64)?;
    let model = fixture::load(
        "tune-batch",
        &bytes,
        Device::Cpu,
        GgufLoadOptions::default(),
    )?;
    let live = evaluator(model, Path::new("synthetic.gguf"))?;
    assert!(live.model.supports_batch_decode());
    let mut cfg = TuneConfig::default();
    cfg.serve.slots = 2;
    let decoder = decode::Decoder::new(&live.model, cfg.serve.spec_k, None)?;
    let mut slots = decoder.prefill_slots(
        &[2, 3, 4, 5],
        KvCacheConfig::default(),
        live.eff_slots(&cfg),
    )?;
    let mut tokens = [Vec::new(), Vec::new()];
    decoder.run(&mut slots, 8, |slot, tok| tokens[slot].push(tok))?;
    assert_eq!(decoder.widest_forward.get(), (2, 2));
    assert_eq!(tokens[0].len(), 8);
    assert_eq!(tokens[0], tokens[1]);
    let mut single = decoder.prefill_slots(&[2, 3, 4, 5], KvCacheConfig::default(), 1)?;
    let mut serial = Vec::new();
    decoder.run(&mut single, 8, |_, tok| serial.push(tok))?;
    assert_eq!(tokens[0], serial);
    Ok(())
}

#[test]
fn live_tune_verifies_inline_mtp_with_full_and_pruned_draft_heads() -> rustymetal::Result<()> {
    let dir = tmp_path::TmpPath::dir("rustymetal-tune-inline-mtp", "model");
    let bytes = fixture::build_synthetic_deepseek2_mtp_gguf("deepseek2", 2, true, true, 64)?;
    let model = fixture::load("tune-mtp", &bytes, Device::Cpu, GgufLoadOptions::default())?;
    let mut live = evaluator(model, &dir)?;
    let table = rustymetal::mtp::default_pruned_head_table_path(Some(&dir));
    std::fs::write(
        table,
        encode_rmvf(64, pruned_head_tokenizer_sha256(&live.tok), &[0, 1, 2, 3]),
    )
    .map_err(|e| rustymetal::Error::Io(e.to_string()))?;
    let mut cfg = TuneConfig::default();
    cfg.serve.spec_k = 2;
    cfg.serve.slots = 2;
    assert!(live.check_lever_wired("spec_k").is_ok());
    assert!(live.check_lever_wired("pruned_draft_head").is_ok());
    let err = rustymetal::Error::Internal;
    let prompt = &[2, 3, 4, 5];
    let kv = KvCacheConfig::default();
    let plain = decode::Decoder::new(&live.model, 0, None)?;
    let mut slots = plain.prefill_slots(prompt, kv, 2)?;
    let mut expected = [Vec::new(), Vec::new()];
    plain.run(&mut slots, 12, |slot, tok| expected[slot].push(tok))?;

    for mode in ["off", "256", "512", "auto"] {
        cfg.serve.pruned_draft_head = mode.into();
        let pruned = live.pruned_head(&cfg).map_err(err)?;
        assert_eq!(pruned.is_some(), mode != "off");
        let decoder = decode::Decoder::new(&live.model, cfg.serve.spec_k, pruned.as_ref())?;
        let mut slots = decoder.prefill_slots(prompt, kv, 2)?;
        let mut actual = [Vec::new(), Vec::new()];
        decoder.run(&mut slots, 12, |slot, tok| actual[slot].push(tok))?;
        assert_eq!(decoder.widest_forward.get(), (2, 6));
        assert_eq!(actual, expected, "draft head mode {mode}");

        let panel = build_multi_length_panel(prompt, &[], 64, 8, 64, false);
        let metrics = live.run_arm(&cfg, &panel).map_err(err)?;
        assert!(metrics.primary.is_finite() && metrics.primary > 0.0);
        assert!(metrics.secondary.is_finite() && metrics.secondary > 0.0);
    }
    Ok(())
}

#[path = "../../../../../tests/serve/qwen4_mtp_fixture.rs"]
pub(crate) mod qwen4_fixture;

#[test]
fn live_tune_batches_qwen4_mtp_and_rolls_back_each_slot_independently() -> rustymetal::Result<()> {
    let path = tmp_path::TmpPath::new("rustymetal-tune-qwen4-mtp", "model.gguf");
    qwen4_fixture::write_qwen4_mtp_gguf(&path)?;
    let model = rustymetal::gguf::Gguf::open(&path, Device::Cpu)?.load_model()?;
    assert!(model.supports_batch_decode());
    assert!(matches!(model.mtp_head(), Some(rustymetal::mtp::MtpHeadRef::Qwen4(_))));
    let live = evaluator(model, &path)?;
    let model = &live.model;
    let mut cfg = TuneConfig::default();
    cfg.serve.spec_k = 4;
    let mut bounds = super::super::ModelKnobBounds::default();
    live.refine_seed(&mut cfg, &mut bounds);
    assert_eq!(cfg.serve.spec_k, 3);
    let candidates: Vec<_> = super::super::candidates_for("spec_k", &cfg, bounds)
        .iter().map(|candidate| candidate.config.serve.spec_k).collect();
    assert_eq!(candidates, [0, 1, 2]);

    let kv = KvCacheConfig::default();
    let plain = decode::Decoder::new(model, 0, None)?;
    let anchor_prompt = &[97, 98, 99, 100];
    let other_prompt = &[109, 110, 111, 112];
    let mut missing_state = plain.prefill_slots(anchor_prompt, kv, 2)?;
    let decoder = decode::Decoder::new(model, cfg.serve.spec_k, None)?;
    assert!(matches!(
        decoder.run(&mut missing_state, 4, |_, _| {}),
        Err(rustymetal::Error::Internal(message)) if message == "tune: MTP slot missing matching draft state"
    ));

    // Identical prompts commit an accepted draft in both slots on the same tick.
    // With a different sibling prompt, only slot 0 accepts on that tick.
    for (sibling, sync_width, verify_counts) in [
        (anchor_prompt, 2, [(0, 1, 1), (1, 1, 1)]),
        (other_prompt, 1, [(0, 1, 1), (1, 0, 2)]),
    ] {
        let mut slots = [plain.prefill(anchor_prompt, kv)?, plain.prefill(sibling, kv)?];
        let mut expected = [Vec::new(), Vec::new()];
        plain.run(&mut slots, 12, |slot, tok| expected[slot].push(tok))?;

        let decoder = decode::Decoder::new(model, cfg.serve.spec_k, None)?;
        let mut slots = [decoder.prefill(anchor_prompt, kv)?, decoder.prefill(sibling, kv)?];
        let mut actual = [Vec::new(), Vec::new()];
        decoder.run(&mut slots, 12, |slot, tok| actual[slot].push(tok))?;
        assert_eq!(actual, expected);
        assert_eq!(decoder.widest_forward.get(), (2, 8));
        assert_eq!(decoder.widest_mtp_batch.get(), (2, sync_width));
        let counts = decoder.verify_counts.borrow();
        assert_eq!(counts.get(18..20), Some(verify_counts.as_slice()), "{counts:?}");
    }
    Ok(())
}

#[test]
fn flash_attention_support_excludes_deepseek2_and_admits_qwen3_gqa() -> rustymetal::Result<()> {
    use rustymetal::nn::{Config, Weights};
    use std::collections::HashMap;

    let bytes = fixture::build_synthetic_deepseek2_mtp_gguf("deepseek2", 1, true, false, 64)?;
    let deepseek = fixture::load("tune-flash-support", &bytes, Device::Cpu, GgufLoadOptions::default())?;
    let kv = KvCacheConfig::default();
    assert!(deepseek.deepseek2.is_some());
    assert!(!supports_flash_attention(&deepseek, &kv));

    let config = Config::from_json(&json::parse(r#"{
        "model_type":"qwen3","hidden_size":8,"num_hidden_layers":1,"num_attention_heads":2,
        "num_key_value_heads":1,"head_dim":4,"intermediate_size":16,"vocab_size":8,
        "tie_word_embeddings":true,"rope_theta":10000.0,"rms_norm_eps":1e-6
    }"#)?)?;
    let mut weights = HashMap::new();
    for (name, shape) in [
        ("model.embed_tokens.weight", &[8, 8][..]),
        ("model.norm.weight", &[8]),
        ("model.layers.0.input_layernorm.weight", &[8]),
        ("model.layers.0.post_attention_layernorm.weight", &[8]),
        ("model.layers.0.self_attn.q_proj.weight", &[8, 8]),
        ("model.layers.0.self_attn.k_proj.weight", &[4, 8]),
        ("model.layers.0.self_attn.v_proj.weight", &[4, 8]),
        ("model.layers.0.self_attn.o_proj.weight", &[8, 8]),
        ("model.layers.0.mlp.gate_proj.weight", &[16, 8]),
        ("model.layers.0.mlp.up_proj.weight", &[16, 8]),
        ("model.layers.0.mlp.down_proj.weight", &[8, 16]),
    ] {
        weights.insert(name.into(), rustymetal::Array::from_slice(&vec![0.0; shape.iter().product()], shape, Device::Cpu)?);
    }
    let gqa = LlamaModel::from_weights(config, &Weights::from_arrays(weights), Device::Cpu)?;
    assert!(supports_flash_attention(&gqa, &kv));
    Ok(())
}
