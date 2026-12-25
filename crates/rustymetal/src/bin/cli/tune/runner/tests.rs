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
