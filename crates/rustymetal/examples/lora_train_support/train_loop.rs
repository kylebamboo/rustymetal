//! Training step loop for `lora-train` with fused `accum == 1` preservation, zero-extra-eval
//! micro-batch telemetry buffering, scoped `KernelTraceGuard`, periodic saves, and cooperative
//! step-boundary yielding.

use super::ckpt::LoraCheckpointCtx;
use super::loop_guard::{self, LoopDepthGuard};
use super::memory_trace::{MicroBatch, TrainingMemoryTrace};
use super::yield_ctl;
use rustymetal::lora::checkpoint::{PeriodicCheckpointConfig, SaveReason};
use rustymetal::lora::telemetry::{
    KernelTraceGuard, MicroBatchSpec, OptStepEvent, StepTelemetryBuffer, TrainingTelemetrySession,
};
use rustymetal::lora::{AccumulationEvent, Batch, LoraTrainer};
use rustymetal::nn::LlamaModel;
use rustymetal::optim::LrSchedule;
use rustymetal::{Error, Result};
use std::time::Instant;

pub(super) struct TrainLoopOut {
    pub(super) completed_steps: usize,
    pub(super) next: usize,
    pub(super) total_rows: usize,
    pub(super) yielded_at: Option<usize>,
    pub(super) elapsed_secs: f64,
}

pub(super) struct TrainLoopCtx<'a> {
    pub(super) trainer: &'a mut LoraTrainer,
    pub(super) model: &'a mut LlamaModel,
    pub(super) sched: LrSchedule,
    pub(super) examples: &'a [(Vec<u32>, Vec<bool>)],
    pub(super) probe_examples: &'a [(Vec<u32>, Vec<bool>)],
    pub(super) batch: usize,
    pub(super) accum: usize,
    pub(super) pad: u32,
    pub(super) start_step: usize,
    pub(super) end_step: usize,
    pub(super) next: usize,
    pub(super) trace_peak_mem: bool,
    pub(super) periodic_cfg: PeriodicCheckpointConfig,
    pub(super) ckpt: &'a LoraCheckpointCtx<'a>,
    pub(super) depth_guard: &'a mut Option<LoopDepthGuard>,
    pub(super) yield_ctl: &'a yield_ctl::YieldController,
    pub(super) memory: &'a TrainingMemoryTrace,
    pub(super) telemetry: &'a mut TrainingTelemetrySession,
}

pub(super) fn run_train_loop(ctx: TrainLoopCtx<'_>) -> Result<TrainLoopOut> {
    let TrainLoopCtx {
        trainer,
        model,
        sched,
        examples,
        probe_examples,
        batch,
        accum,
        pad,
        start_step,
        end_step,
        mut next,
        trace_peak_mem,
        periodic_cfg,
        ckpt,
        depth_guard,
        yield_ctl,
        memory,
        telemetry,
    } = ctx;

    let mut yield_cb = yield_ctl.step_callback(end_step);
    let mut yielded_at: Option<usize> = None;
    let mut completed_steps = start_step;
    let mut total_rows = 0usize;
    let t1 = Instant::now();

    for s in start_step..end_step {
        memory.training("batch_setup", s, None);
        let opt_step = s + 1;
        let mut mbs = Vec::with_capacity(accum);
        let mut mb_specs = Vec::with_capacity(accum);
        for _ in 0..accum {
            let mb_cursor = next;
            let seqs: Vec<(Vec<u32>, Vec<bool>)> =
                (0..batch).map(|i| examples[(next + i) % examples.len()].clone()).collect();
            next += batch;
            let b = Batch::new(seqs, pad)?;
            mb_specs.push(MicroBatchSpec {
                example_idx: mb_cursor as u64,
                seq_width: b.width() as u64,
                supervised_tokens: b.targets() as u64,
            });
            mbs.push(b);
        }
        let rows: usize = mbs.iter().map(|b| b.len() * b.width()).sum();
        let step_lr = sched.lr_at(s);
        trainer.set_lr(step_lr);

        let mut step_buf = telemetry
            .is_jsonl_active()
            .then(|| StepTelemetryBuffer::new(opt_step, mb_specs));
        let step_gpu0 = rustymetal::alloc::gpu_seconds();
        let ts = Instant::now();
        let trace_guard = telemetry.should_trace_step(opt_step).then(|| {
            if cfg!(target_os = "macos") && model.device == rustymetal::Device::Gpu {
                KernelTraceGuard::enter_attributed(opt_step)
            } else {
                KernelTraceGuard::enter(opt_step)
            }
        });
        let step_trace_active = trace_guard.as_ref().is_some_and(KernelTraceGuard::is_armed);

        let st = if accum == 1 {
            let batch_info = Some(MicroBatch { index: 1, total: 1, width: mbs[0].width() });
            memory.training("fused_step", s, batch_info);
            if step_buf.is_some() {
                rustymetal::alloc::reset_step_peak();
            }
            let stats = trainer.step_batch(model, &mbs[0])?;
            memory.training("fused_step_done", s, batch_info);
            if let Some(buf) = step_buf.as_mut() {
                buf.push_fused_micro_batch(None);
            }
            stats
        } else if trace_peak_mem || step_buf.is_some() {
            trainer.step_accum_with_observer(model, &mbs, |event| {
                match event {
                    AccumulationEvent::MicroBatchStart(i) => {
                        if let Some(buf) = step_buf.as_mut() {
                            buf.on_micro_batch_start(i);
                        }
                        let info = Some(MicroBatch { index: i + 1, total: mbs.len(), width: mbs[i].width() });
                        memory.training("micro_batch", s, info);
                    }
                    AccumulationEvent::MicroBatchEnd(i) => {
                        if let Some(buf) = step_buf.as_mut() {
                            buf.on_micro_batch_end(i, None);
                        }
                        let info = Some(MicroBatch { index: i + 1, total: mbs.len(), width: mbs[i].width() });
                        memory.training("micro_batch_done", s, info);
                    }
                    AccumulationEvent::OptimizerStart => memory.training("optimizer_step", s, None),
                    AccumulationEvent::OptimizerEnd => memory.training("optimizer_done", s, None),
                }
            })?
        } else {
            trainer.step_accum(model, &mbs)?
        };

        // Tear down kernel trace guard BEFORE any disk I/O, probe evals, or logging.
        let step_trace = trace_guard.map(KernelTraceGuard::finish);
        let dt = ts.elapsed().as_secs_f64();
        if let Some(diagnostic) = step_trace.as_ref()
            .and_then(|trace| trace.stage0_attribution.as_ref())
            .and_then(rustymetal::alloc::TrainAttributionReport::diagnostic)
        {
            eprintln!("{diagnostic}");
        }
        let step_gpu_ms = (rustymetal::alloc::gpu_seconds() - step_gpu0).max(0.0) * 1e3;
        let opt_ev = OptStepEvent {
            vfdpo: None,
            opt_step: opt_step as u64,
            loss: f64::from(st.loss),
            lr: f64::from(step_lr),
            grad_norm: f64::from(st.grad_norm),
            step_elapsed_ms: dt * 1e3,
            step_gpu_ms,
            supervised_tokens: st.targets as u64,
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
        if let Some(loss_aux) = st.loss_aux {
            eprintln!(
                "step {s:4}  toks {rows:5}  targets {:5}  lr {:8.2e}  loss {:8.4}  loss_main {:8.4}  loss_aux {:8.4}  grad_norm {:8.4}  max_frob {:.4e}  rms_frob {:.4e}  clamped {}  {:6.0} ms  {:6.0} tok/s",
                st.targets, step_lr, st.loss, st.loss_main, loss_aux, st.grad_norm,
                st.max_lora_frob, st.max_lora_rms_frob, st.clamped_lora_modules, dt * 1e3, rows as f64 / dt
            );
        } else {
            eprintln!(
                "step {s:4}  toks {rows:5}  targets {:5}  lr {:8.2e}  loss {:8.4}  grad_norm {:8.4}  max_frob {:.4e}  rms_frob {:.4e}  clamped {}  {:6.0} ms  {:6.0} tok/s",
                st.targets, step_lr, st.loss, st.grad_norm,
                st.max_lora_frob, st.max_lora_rms_frob, st.clamped_lora_modules, dt * 1e3, rows as f64 / dt
            );
        }
        if s == start_step && let Some(trace) = memory.snapshot() {
            eprintln!("{}", trace.summary_line());
        }
        let mut depth_passed = false;
        if let Some(guard) = depth_guard.as_mut()
            && guard.should_eval(completed_steps)
        {
            memory.training("loop_depth_eval", completed_steps, None);
            ckpt.check_bank_outputs()?;
            let rep = guard.evaluate_with(completed_steps, || {
                loop_guard::eval_inkling2_probe_set(model, probe_examples)
            })?;
            if !rep.passed {
                let reason = rep.reasons.join("; ");
                eprintln!("loop-depth guard aborted at step {completed_steps}: {reason}");
                return Err(Error::InvalidArgument(format!(
                    "loop-depth guard aborted at step {completed_steps}: {reason}"
                )));
            }
            depth_passed = true;
        }
        if yield_ctl::check_step_boundary(completed_steps, &mut yield_cb) {
            yielded_at = Some(completed_steps);
            break;
        }
        if depth_passed && completed_steps < end_step {
            ckpt.save_to_out(trainer, model, next, completed_steps, SaveReason::PeriodicStep, memory, telemetry)?;
        } else if !depth_passed && periodic_cfg.should_save(completed_steps, end_step) {
            let _ = ckpt.save_periodic(trainer, model, next, completed_steps, depth_guard.as_ref(), memory, telemetry)?;
        }
    }

    Ok(TrainLoopOut {
        completed_steps,
        next,
        total_rows,
        yielded_at,
        elapsed_secs: t1.elapsed().as_secs_f64(),
    })
}
