use super::{
    TELEMETRY_LOCK, tmp_path::TmpPath,
    train_s3_selective_and_probe::write_tiny_gemma4_gguf_with_context,
    train_telemetry_trace::tiny_model,
};
use rustymetal::extent::{RmStreamChunkInput, RmStreamReader, write_rmstream_file};
use rustymetal::grad::value_and_grad;
use rustymetal::lora::telemetry::{KernelTraceGuard, StepRange};
use rustymetal::lora::{self, Batch, LOSS_CHUNK_ROWS_FORCE, LoraAdapter, LoraConfig, LoraTrainer};
use rustymetal::nn::{Linear, TrainingCheckpointSchedule};
use rustymetal::{Array, Device, Dtype, Error, alloc, json::Json};
use std::sync::atomic::Ordering;

const INCOMPLETE: &str = "train-s4: Stage 0 GPU time attribution incomplete";
const NO_WINNER: &str = "train-s4: Stage 0 did not qualify a backward kernel";

fn eval_exp() {
    let x = Array::from_slice(&[1.0f32, 2.0], &[2], Device::Gpu).unwrap();
    x.try_exp().unwrap().eval().unwrap();
}

fn assert_trace_restored() {
    assert!(!alloc::kernel_profile_active());
    assert!(!alloc::kernel_trace_active());
    assert!(alloc::kernel_profile().is_empty());
    assert!(alloc::kernel_trace().is_empty());
}

#[test]
fn stage0_refuses_foreign_eval_and_restores_trace() {
    let _serial = TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let trace = KernelTraceGuard::enter_attributed(1);
    assert!(trace.is_armed());
    assert!(alloc::kernel_trace_active());
    std::thread::spawn(eval_exp).join().unwrap();
    let trace = trace.finish();
    assert_eq!(
        trace.stage0_attribution.as_ref().unwrap().diagnostic(),
        Some(INCOMPLETE)
    );
    let json = trace.to_json_value();
    let report = json.get("stage0_attribution").unwrap();
    assert_eq!(
        report.get("failure"),
        Some(&Json::String(
            "foreign eval overlapped the trace window".into()
        ))
    );
    assert_trace_restored();

    let trace = KernelTraceGuard::enter_attributed(2);
    assert!(trace.is_armed());
    eval_exp();
    assert!(alloc::kernel_profile_active());
    drop(trace);
    assert_trace_restored();

    let trace = KernelTraceGuard::enter_attributed(3);
    assert!(trace.is_armed());
    eval_exp();
    let trace = trace.finish();
    assert_eq!(
        trace.stage0_attribution.as_ref().unwrap().diagnostic(),
        Some(NO_WINNER)
    );
    let json = trace.to_json_value();
    let report = json.get("stage0_attribution").unwrap();
    assert_eq!(report.get("failure"), Some(&Json::Null));
    let step = report.get("step").unwrap();
    assert!(step.get("gpu_ns").unwrap().as_u64().unwrap() > 0);
    assert!(step.get("dispatches").unwrap().as_u64().unwrap() > 0);
    assert_trace_restored();
}

#[test]
fn stage0_refuses_ticket_submitted_before_window_and_dropped_during_attempt() {
    let _serial = TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = TmpPath::dir("stage0_ticket", "rmstream");
    let chunk = RmStreamChunkInput {
        h_bytes: 1.0f32.to_le_bytes().repeat(4),
        tokens: vec![1],
        sup_pos: Vec::new(),
        records: Vec::new(),
    };
    let half_buffer = 1 << 20;
    write_rmstream_file(
        &dir,
        "ticket.rmts",
        1,
        1,
        4,
        Dtype::F32,
        2,
        [0; 32],
        [0; 32],
        &[chunk.clone(), chunk],
        half_buffer,
    )
    .unwrap();
    let mut stream = RmStreamReader::open(
        &dir.join("ticket.rmts"),
        None,
        None,
        half_buffer,
        Device::Gpu,
    )
    .unwrap();
    let counters = || {
        (
            alloc::command_buffers(),
            alloc::gpu_seconds().to_bits(),
            alloc::dispatches(),
        )
    };
    let before_submit = counters();
    let mut attempted = None;
    // stream_epoch calls the second callback with the first EvalTicket still held.
    // An error drops the ticket through the normal InFlight drop path.
    let err = stream
        .stream_epoch(|chunk| {
            if chunk.chunk_idx == 0 {
                return Ok(Some(vec![chunk.h.try_exp()?]));
            }
            let before = counters();
            assert_eq!(before.0 - before_submit.0, 1);
            assert_eq!(before.1, before_submit.1);
            attempted = Some((before, KernelTraceGuard::enter_attributed(1)));
            Err(Error::Internal("drop the in-flight test ticket".into()))
        })
        .unwrap_err();
    assert!(matches!(err, Error::Internal(s) if s == "drop the in-flight test ticket"));
    let (before, trace) = attempted.unwrap();
    assert!(!trace.is_armed());
    let trace = trace.finish();
    assert_eq!(
        trace.stage0_attribution.as_ref().unwrap().diagnostic(),
        Some(INCOMPLETE)
    );
    let json = trace.to_json_value();
    assert_eq!(
        json.get("stage0_attribution").unwrap().get("failure"),
        Some(&Json::String("eval work already open or in flight".into()))
    );
    assert_eq!(counters(), before);
    assert_trace_restored();

    let trace = KernelTraceGuard::enter_attributed(2);
    assert!(trace.is_armed());
    eval_exp();
    let trace = trace.finish();
    assert_eq!(
        trace.stage0_attribution.as_ref().unwrap().diagnostic(),
        Some(NO_WINNER)
    );
    let json = trace.to_json_value();
    assert_eq!(
        json.get("stage0_attribution").unwrap().get("failure"),
        Some(&Json::Null)
    );
    assert_trace_restored();
}

#[test]
fn stage0_head_gate_matches_dispatch_eligibility() {
    let _serial = TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut model = tiny_model(Device::Gpu, 77);
    let standalone = model.lm_head.take().unwrap();
    struct ChunkReset;
    impl Drop for ChunkReset {
        fn drop(&mut self) {
            LOSS_CHUNK_ROWS_FORCE.store(0, Ordering::Relaxed);
        }
    }
    let _reset = ChunkReset;
    LOSS_CHUNK_ROWS_FORCE.store(8, Ordering::Relaxed);
    let ids = [1; 18];
    let mut mask = [true; 18];
    mask[0] = false;

    let diagnose = |model: &rustymetal::nn::LlamaModel, active, eligible| {
        let tied = model.lm_head.is_none();
        let head = model
            .lm_head
            .as_ref()
            .or_else(|| model.embed.resident_linear())
            .unwrap();
        let Linear::Dense { w, .. } = head else {
            panic!("expected a dense BF16 head");
        };
        w.eval().unwrap();
        let trace = KernelTraceGuard::enter_attributed(1);
        assert!(trace.is_armed());
        let leaves = if active {
            vec![w.clone()]
        } else {
            vec![model.norm.weight.clone()]
        };
        let (loss, grads) = value_and_grad(|_| lora::loss(model, &ids, &mask), &leaves).unwrap();
        let roots: Vec<_> = grads.iter().chain([&loss]).collect();
        rustymetal::eval(&roots).unwrap();
        let json = trace.finish().to_json_value();
        let report = json.get("stage0_attribution").unwrap();
        // Tiny-workload timings may straddle the selection cutoff even with a reconciled ledger.
        let failure = report.get("failure").unwrap();
        assert!(
            failure.is_null()
                || failure.as_str() == Some("ambiguity can change eligibility or rank"),
            "unexpected failure: {failure:?}"
        );
        assert!(report.to_json().contains(if tied {
            r#""tied":true"#
        } else {
            r#""tied":false"#
        }));
        let credited = report
            .get("candidates")
            .unwrap()
            .get("3A Exact")
            .unwrap()
            .get("gpu_ns")
            .unwrap()
            .as_u64()
            .unwrap();
        let total = report
            .get("step")
            .unwrap()
            .get("gpu_ns")
            .unwrap()
            .as_u64()
            .unwrap();
        assert!(total > 0);
        assert_eq!(credited > 0, eligible, "tied={tied}, active={active}");
    };

    diagnose(&model, false, true);
    diagnose(&model, true, false);
    let Linear::Dense { w, .. } = &standalone else {
        panic!("expected a dense BF16 head");
    };
    let noncontiguous = w
        .try_t()
        .unwrap()
        .try_contiguous()
        .unwrap()
        .try_t()
        .unwrap();
    model.lm_head = Some(standalone);
    diagnose(&model, false, true);
    assert!(!noncontiguous.is_row_major());
    model.lm_head = Some(Linear::Dense {
        w: noncontiguous,
        bias: None,
    });
    diagnose(&model, false, false);
}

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
            .adamw().unwrap()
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
    assert_eq!(diagnostic, Some(NO_WINNER));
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
