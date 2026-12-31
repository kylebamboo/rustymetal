use super::{
    TELEMETRY_LOCK, tmp_path::TmpPath,
    train_s3_selective_and_probe::write_tiny_gemma4_gguf_with_context,
};
use rustymetal::lora::telemetry::{KernelTraceGuard, StepRange};
use rustymetal::lora::{Batch, LoraAdapter, LoraConfig, LoraTrainer};
use rustymetal::nn::TrainingCheckpointSchedule;
use rustymetal::{Array, Device};

#[test]
fn stage0_trace_preserves_exact_replay_and_plan_keys() {
    let _serial = TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let tmp = TmpPath::dir("stage0_gemma4", "gguf");
    let path = tmp.join("tiny.gguf");
    write_tiny_gemma4_gguf_with_context(&path, false, 512);
    let steps = StepRange::parse("2..=2").unwrap();
    let ids: Vec<_> = (0..258u32).map(|id| 1 + id % 31).collect();
    let mut targets = vec![true; ids.len()];
    targets[0] = false;
    let batch = Batch::single(&ids, &targets).unwrap();

    let run = |traced| {
        let mut model = rustymetal::gguf::Gguf::open(&path, Device::Gpu)
            .unwrap()
            .load_model()
            .unwrap();
        model
            .apply_checkpoint_schedule(TrainingCheckpointSchedule::Mask(vec![true, true, true]))
            .unwrap();
        let cfg = LoraConfig {
            r: 2,
            alpha: 4.0,
            dropout: 0.2,
            seed: 19,
            ..LoraConfig::default()
        };
        LoraAdapter::new(&model, cfg)
            .unwrap()
            .install_into(&mut model)
            .unwrap();
        let mut trainer = LoraTrainer::new(&model, 0.002, 0.0).unwrap();
        let mut loss = Vec::new();
        let mut report = None;
        let before = rustymetal::plan_cache_thread_stats().0;
        for step in 1..=3 {
            let trace =
                (traced && steps.contains(step)).then(|| KernelTraceGuard::enter_attributed(step));
            loss.push(
                trainer
                    .step_batch(&mut model, &batch)
                    .unwrap()
                    .loss
                    .to_bits(),
            );
            if let Some(trace) = trace {
                let trace = trace.finish();
                assert_eq!(trace.opt_step, 2);
                report = Some((
                    trace.stage0_attribution.as_ref().unwrap().diagnostic(),
                    trace.to_json_value().to_json(),
                ));
            }
        }
        let hits = rustymetal::plan_cache_thread_stats().0 - before;
        let bits = |a: &Array| {
            a.to_vec()
                .unwrap()
                .into_iter()
                .map(f32::to_bits)
                .collect::<Vec<_>>()
        };
        let params = model
            .adapter
            .as_ref()
            .unwrap()
            .params()
            .iter()
            .map(bits)
            .collect::<Vec<_>>();
        let adam = trainer
            .opt()
            .state()
            .into_iter()
            .map(bits)
            .collect::<Vec<_>>();
        ((loss, params, adam), report, hits)
    };
    let (stock, none, _) = run(false);
    assert!(none.is_none());
    let (traced, report, hits) = run(true);
    assert_eq!(
        stock, traced,
        "trace-only provenance must preserve loss, adapter and AdamW bits"
    );
    assert!(
        hits > 0,
        "the traced run must reuse cached structural plans"
    );
    let (diagnostic, json) = report.unwrap();
    assert_eq!(
        diagnostic,
        Some("train-s4: Stage 0 did not qualify a backward kernel")
    );
    for detail in [
        "attn_vjp(0,swa,8,256)",
        "attn_vjp(1,global,16,256)",
        "attn_vjp(0,swa,8,1)",
        "attention_gqa_fold",
        "attention_key_fold",
        "attention_forward",
        r#""phase":"forward""#,
        r#""phase":"replay""#,
        r#""phase":"backward""#,
        r#""phase":"optimizer""#,
    ] {
        assert!(json.contains(detail), "missing {detail}");
    }
}
