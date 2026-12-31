//! Training step loop for `dpo-train`: covers all 4 DPO execution paths (`step_batch`,
//! `step_batch_indexed`, `step_accum_with_observer`, `step_accum_indexed_with_observer`) with
//! zero extra `eval` sync barriers, scoped `KernelTraceGuard`, periodic saves, and cooperative
//! step-boundary yielding.

use super::check_step0_ref_parity;
use super::ckpt::DpoCheckpointCtx;
use super::yield_ctl;
use rustymetal::dpo::{
    DpoAccumulationEvent, DpoConfig, DpoTrainer, PreferenceBatch, PreferencePair,
    WeightedPreferencePair,
};
use rustymetal::lora::checkpoint::PeriodicCheckpointConfig;
use rustymetal::lora::telemetry::{
    DpoMicroBatchFields, KernelTraceGuard, MicroBatchSpec, OptStepEvent, StepTelemetryBuffer,
    TrainingTelemetrySession,
};
use rustymetal::nn::LlamaModel;
use rustymetal::optim::LrSchedule;
use rustymetal::preflight::PeakMemTracer;
use rustymetal::{Array, Result};
use std::time::Instant;

pub(super) struct DpoLoopOut {
    pub(super) completed_steps: usize,
    pub(super) next: usize,
    pub(super) total_rows: usize,
    pub(super) yielded_at: Option<usize>,
    pub(super) elapsed_secs: f64,
}

pub(super) struct DpoLoopCtx<'a> {
    pub(super) trainer: &'a mut DpoTrainer,
    pub(super) model: &'a mut LlamaModel,
    pub(super) dpo_cfg: DpoConfig,
    pub(super) sched: LrSchedule,
    pub(super) pairs: &'a [PreferencePair],
    pub(super) weighted: Option<&'a [WeightedPreferencePair]>,
    pub(super) batch: usize,
    pub(super) accum: usize,
    pub(super) pad: u32,
    pub(super) use_ref_cache: bool,
    pub(super) step0_refs: &'a mut Option<(Array, Array)>,
    pub(super) start_step: usize,
    pub(super) end_step: usize,
    pub(super) next: usize,
    pub(super) periodic_cfg: PeriodicCheckpointConfig,
    pub(super) ckpt: &'a DpoCheckpointCtx<'a>,
    pub(super) yield_ctl: &'a yield_ctl::YieldController,
    pub(super) tracer: Option<&'a PeakMemTracer>,
    pub(super) telemetry: &'a mut TrainingTelemetrySession,
}

pub(super) fn run_dpo_loop(ctx: DpoLoopCtx<'_>) -> Result<DpoLoopOut> {
    let DpoLoopCtx {
        trainer,
        model,
        dpo_cfg,
        sched,
        pairs,
        weighted,
        batch,
        accum,
        pad,
        use_ref_cache,
        step0_refs,
        start_step,
        end_step,
        mut next,
        periodic_cfg,
        ckpt,
        yield_ctl,
        tracer,
        telemetry,
    } = ctx;

    let mut yield_cb = yield_ctl.step_callback(end_step);
    let mut yielded_at: Option<usize> = None;
    let mut completed_steps = start_step;
    let mut total_rows = 0usize;
    let t1 = Instant::now();

    for s in start_step..end_step {
        let opt_step = s + 1;
        let mut mbs = Vec::with_capacity(accum);
        let mut mb_specs = Vec::with_capacity(accum);
        for _ in 0..accum {
            let mb_cursor = next;
            let idxs: Vec<usize> = (0..batch).map(|i| (next + i) % pairs.len()).collect();
            let pb = if let Some(weighted) = weighted {
                PreferenceBatch::new_weighted(idxs.iter().map(|&i| weighted[i].clone()).collect(), pad)?
            } else {
                PreferenceBatch::new(idxs.iter().map(|&i| pairs[i].clone()).collect(), pad)?
            };
            next += batch;
            mb_specs.push(MicroBatchSpec {
                example_idx: mb_cursor as u64,
                seq_width: pb.seq_width() as u64,
                supervised_tokens: pb.supervised_tokens() as u64,
            });
            mbs.push((pb, idxs));
        }
        // Step-0 parity check runs outside KernelTraceGuard so it never pollutes --trace-kernels.
        if let Some(refs) = step0_refs.take() {
            check_step0_ref_parity(model, &mbs[0].0, &mbs[0].1, &dpo_cfg, &refs)?;
        }
        let rows: usize = mbs.iter().map(|(b, _)| b.forward_rows()).sum();
        let step_sup_tokens: u64 = mb_specs.iter().map(|sp| sp.supervised_tokens).sum();
        let step_lr = sched.lr_at(s);
        trainer.set_lr(step_lr);

        let mut step_buf = telemetry
            .is_jsonl_active()
            .then(|| StepTelemetryBuffer::new(opt_step, mb_specs));
        let step_gpu0 = rustymetal::alloc::gpu_seconds();
        let ts = Instant::now();
        let trace_guard = telemetry.begin_step_trace(opt_step);
        let step_trace_active = trace_guard.is_some();

        let st = if use_ref_cache {
            if accum == 1 {
                if step_buf.is_some() {
                    rustymetal::alloc::reset_step_peak();
                }
                let stats = trainer.step_batch_indexed(model, &mbs[0].0, &mbs[0].1)?;
                if let Some(buf) = step_buf.as_mut() {
                    buf.push_fused_micro_batch(Some(DpoMicroBatchFields {
                        chosen_logp_delta: f64::from(stats.chosen_reward),
                        rejected_logp_delta: f64::from(stats.rejected_reward),
                        margin: f64::from(stats.margin),
                    }));
                }
                stats
            } else if let Some(buf) = step_buf.as_mut() {
                trainer.step_accum_indexed_with_observer(model, &mbs, |event| match event {
                    DpoAccumulationEvent::MicroBatchStart(i) => buf.on_micro_batch_start(i),
                    DpoAccumulationEvent::MicroBatchEnd(i, m) => buf.on_micro_batch_end(
                        i,
                        Some(DpoMicroBatchFields {
                            chosen_logp_delta: f64::from(m.chosen_logp_delta),
                            rejected_logp_delta: f64::from(m.rejected_logp_delta),
                            margin: f64::from(m.margin),
                        }),
                    ),
                    DpoAccumulationEvent::OptimizerStart | DpoAccumulationEvent::OptimizerEnd => {}
                })?
            } else {
                trainer.step_accum_indexed(model, &mbs)?
            }
        } else if accum == 1 {
            if step_buf.is_some() {
                rustymetal::alloc::reset_step_peak();
            }
            let stats = trainer.step_batch(model, &mbs[0].0)?;
            if let Some(buf) = step_buf.as_mut() {
                buf.push_fused_micro_batch(Some(DpoMicroBatchFields {
                    chosen_logp_delta: f64::from(stats.chosen_reward),
                    rejected_logp_delta: f64::from(stats.rejected_reward),
                    margin: f64::from(stats.margin),
                }));
            }
            stats
        } else {
            let batches: Vec<_> = mbs.into_iter().map(|(b, _)| b).collect();
            if let Some(buf) = step_buf.as_mut() {
                trainer.step_accum_with_observer(model, &batches, |event| match event {
                    DpoAccumulationEvent::MicroBatchStart(i) => buf.on_micro_batch_start(i),
                    DpoAccumulationEvent::MicroBatchEnd(i, m) => buf.on_micro_batch_end(
                        i,
                        Some(DpoMicroBatchFields {
                            chosen_logp_delta: f64::from(m.chosen_logp_delta),
                            rejected_logp_delta: f64::from(m.rejected_logp_delta),
                            margin: f64::from(m.margin),
                        }),
                    ),
                    DpoAccumulationEvent::OptimizerStart | DpoAccumulationEvent::OptimizerEnd => {}
                })?
            } else {
                trainer.step_accum(model, &batches)?
            }
        };

        // Tear down kernel trace guard BEFORE any disk I/O or logging.
        let step_trace = trace_guard.map(KernelTraceGuard::finish);
        let dt = ts.elapsed().as_secs_f64();
        let step_gpu_ms = (rustymetal::alloc::gpu_seconds() - step_gpu0).max(0.0) * 1e3;
        let opt_ev = OptStepEvent {
            vfdpo: st.vfdpo,
            opt_step: opt_step as u64,
            loss: f64::from(st.loss),
            lr: f64::from(step_lr),
            grad_norm: f64::from(st.grad_norm),
            step_elapsed_ms: dt * 1e3,
            step_gpu_ms,
            supervised_tokens: step_sup_tokens,
            metal_run_peak_bytes: u64::try_from(rustymetal::alloc::peak_bytes()).unwrap_or(0),
            kernel_trace_active: step_trace_active,
        };
        telemetry.record_step(
            step_trace,
            step_buf.as_ref().map_or(&[], StepTelemetryBuffer::events),
            &opt_ev,
        )?;

        total_rows += rows;
        completed_steps = opt_step;
        eprintln!(
            "step {s:4}  pairs {:3}  lr {:8.2e}  loss {:8.4}  margin {:+7.3}  acc {:5.1}%  grad_norm {:8.4}  max_frob {:.4e}  rms_frob {:.4e}  clamped {}  {:6.0} ms",
            st.pairs, step_lr, st.loss, st.margin, st.reward_acc * 100.0, st.grad_norm,
            st.max_lora_frob, st.max_lora_rms_frob, st.clamped_lora_modules, dt * 1e3
        );
        if s == start_step && let Some(t) = tracer {
            eprintln!("{}", t.snapshot().summary_line());
        }
        if yield_ctl::check_step_boundary(completed_steps, &mut yield_cb) {
            yielded_at = Some(completed_steps);
            break;
        }
        if periodic_cfg.should_save(completed_steps, end_step) {
            let _ = ckpt.save_periodic(trainer, model, next, completed_steps, telemetry)?;
        }
    }

    Ok(DpoLoopOut {
        completed_steps,
        next,
        total_rows,
        yielded_at,
        elapsed_secs: t1.elapsed().as_secs_f64(),
    })
}
