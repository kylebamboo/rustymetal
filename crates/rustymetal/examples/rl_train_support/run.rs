use super::args::Args;
use super::observer::Observers;
use super::preflight::{Data, load_model};
use super::{CMD, error};
use rustymetal::dpo::rl::prime::PrmInput;
use rustymetal::dpo::rl::{JsonlDaemonRewardProvider, RlTrainer, rl_model_and_tokenizer_sha256};
use rustymetal::lora::checkpoint::{
    LatestCheckpoint, PeriodicCheckpointConfig, ResumeExpectations, RlObjective, SaveReason,
    TrainerCheckpointMeta, TrainerState, save_periodic_checkpoint, write_latest_checkpoint,
};
use rustymetal::lora::telemetry::{TelemetryCliConfig, TelemetryJsonlWriter};
use rustymetal::lora::yield_ctl::{EXIT_TEMPFAIL, YieldConfig, YieldController, format_yield_log};
use rustymetal::lora::{LoraAdapter, LoraConfig};
use rustymetal::nn::LlamaModel;
use rustymetal::optim::{LrSchedule, OptimizerKind};
use rustymetal::{Device, Result};
use std::path::Path;

pub(super) struct Invocation<'a> {
    pub args: &'a Args,
    pub out: &'a Path,
    pub model_path: &'a Path,
    pub data: Data,
    pub device: Device,
    pub lora: LoraConfig,
    pub state: Option<TrainerState>,
    pub objective: RlObjective,
    pub prm: Option<PrmInput>,
    pub judge: JsonlDaemonRewardProvider,
    pub schedule: LrSchedule,
    pub cap: Option<usize>,
    pub ratio: f32,
    pub periodic: PeriodicCheckpointConfig,
    pub telemetry: TelemetryCliConfig,
    pub yield_cfg: YieldConfig,
}

pub(super) fn train(mut run: Invocation<'_>) -> Result<i32> {
    let resume = run.args.path("--resume");
    let resumable = run.args.flag("--save-trainer-state")
        || resume.is_some()
        || run.cap.is_some()
        || run.periodic.is_enabled()
        || run.yield_cfg.is_enabled();
    let digests = if let Some(prm) = &run.prm {
        resumable.then(|| prm.model_digests().clone())
    } else {
        resumable
            .then(|| rl_model_and_tokenizer_sha256(run.model_path))
            .transpose()?
    };
    let expectations = if resume.is_some() {
        let saved = run
            .state
            .as_ref()
            .ok_or_else(|| error("missing resume metadata"))?;
        let (base, tokenizer) = digests
            .as_ref()
            .ok_or_else(|| error("missing model identity"))?;
        let mut expect = ResumeExpectations::new(
            base.clone(),
            tokenizer.clone(),
            run.data.digest.clone(),
            run.data.prompts.len(),
        );
        expect.expected_checkpoint_id = Some(saved.checkpoint_id.clone());
        expect.cli_cmd = Some(CMD);
        expect.raw_mode = Some(run.data.raw);
        expect.optimizer_kind = Some(OptimizerKind::AdamW);
        expect.check_model_digests(saved)?;
        Some(expect)
    } else {
        None
    };
    let load = || load_model(run.model_path, run.device);
    let mut model = if let Some(prm) = &run.prm {
        prm.with_model_inputs(load)?
    } else {
        load()?
    };
    let prm = run
        .prm
        .take()
        .map(|input| input.load(&model, run.args.flag("--skip-preflight")))
        .transpose()?;
    let mut trainer = if let Some((dir, expect)) = resume.zip(expectations) {
        RlTrainer::from_checkpoint(dir, &mut model, &expect, &run.objective)?.trainer
    } else {
        let adapter = match run.args.path("--init-adapter") {
            Some(dir) => LoraAdapter::load(dir, &model)?,
            None => LoraAdapter::new(&model, run.lora.clone())?,
        };
        adapter.install_into(&mut model)?;
        RlTrainer::new(
            &model,
            run.objective.config().clone(),
            run.schedule.max_lr,
            run.ratio,
        )?
    };

    if let Some(prm) = prm {
        trainer.set_prm(prm)?;
    }
    check_prime_outputs(&run)?;
    let mut meta = digests.map(
        |(base_model_sha256, tokenizer_sha256)| TrainerCheckpointMeta {
            base_model_sha256,
            tokenizer_sha256,
            dataset_sha256: run.data.digest.clone(),
            uses_external_data: true,
            raw_mode: run.data.raw,
            no_append_eos: true,
            peft_experts: false,
            batch: 1,
            accum: 1,
            next_example_idx: 0,
            dataset_len: run.data.prompts.len(),
            schedule: run.schedule,
            train_plan: None,
        },
    );
    let observers = Observers {
        tokenizer: &run.data.tokenizer,
        stop_ids: &run.objective.config().stop_ids,
        prefilled_open: run.data.delimiters.assistant_open.contains("<think>"),
    };
    let mut telemetry = run
        .telemetry
        .telemetry_jsonl
        .as_deref()
        .map(|path| TelemetryJsonlWriter::open_append_file(CMD, path))
        .transpose()?;
    kernels::metal::sys::install_interrupt_handler();
    let yield_ctl = YieldController::new(run.yield_cfg.clone(), run.schedule.total_steps);
    let start = trainer.completed_steps() as usize;
    let end = run.cap.map_or(run.schedule.total_steps, |cap| {
        run.schedule.total_steps.min(start.saturating_add(cap))
    });
    while (trainer.completed_steps() as usize) < end {
        let stats = trainer.step_cohort(
            &mut model,
            &run.data.tokenizer,
            &run.data.prompts,
            &mut run.judge,
            Some(&observers),
            &run.schedule,
        )?;
        let completed = stats.completed_steps as usize;
        if let Some(sink) = &mut telemetry {
            sink.write_rl_cohort(&stats)?;
        }
        eprintln!(
            "rl-train: cohort committed {completed}/{} optimizer steps, {} attempts",
            run.schedule.total_steps, stats.attempts
        );
        if let Some(meta) = &mut meta {
            meta.next_example_idx = stats.next_example_idx;
            if completed < end && yield_ctl.poll_step_boundary(completed) {
                run.judge.shutdown()?;
                check_prime_outputs(&run)?;
                save_final(
                    run.out,
                    &trainer,
                    &model,
                    meta,
                    &run.objective,
                    run.periodic,
                    SaveReason::CooperativeYield,
                )?;
                if let Some(path) = yield_ctl.path() {
                    eprintln!(
                        "{}",
                        format_yield_log(completed, run.schedule.total_steps, path)
                    );
                }
                return Ok(EXIT_TEMPFAIL);
            }
            if run.periodic.should_save(completed, end) {
                check_prime_outputs(&run)?;
                save_periodic_checkpoint(
                    run.out,
                    completed as u64,
                    run.schedule.total_steps as u64,
                    run.periodic.keep_last_checkpoints,
                    &[],
                    |dir| {
                        trainer.save_checkpoint(
                            dir,
                            &model,
                            meta,
                            SaveReason::PeriodicStep,
                            &run.objective,
                        )
                    },
                )?;
            }
        }
    }
    run.judge.shutdown()?;
    check_prime_outputs(&run)?;
    if let Some(meta) = &meta {
        save_final(
            run.out,
            &trainer,
            &model,
            meta,
            &run.objective,
            run.periodic,
            SaveReason::Completed,
        )?;
    } else {
        let adapter = model
            .adapter
            .as_ref()
            .ok_or_else(|| error("missing trained adapter"))?;
        rustymetal::lora::checkpoint::save_peft_atomic_and_unlink_stale(run.out, adapter, false)?;
    }
    Ok(0)
}

fn check_prime_outputs(run: &Invocation<'_>) -> Result<()> {
    if let Some(dir) = run.args.path("--prm-adapter") {
        super::prime::validate_outputs(
            dir,
            Some(run.out),
            run.periodic.is_enabled(),
            run.telemetry.telemetry_jsonl.as_deref(),
        )?;
    }
    Ok(())
}

fn save_final(
    out: &Path,
    trainer: &RlTrainer,
    model: &LlamaModel,
    meta: &TrainerCheckpointMeta,
    objective: &RlObjective,
    periodic: PeriodicCheckpointConfig,
    reason: SaveReason,
) -> Result<()> {
    trainer.save_checkpoint(out, model, meta, reason, objective)?;
    if periodic.is_enabled() {
        write_latest_checkpoint(
            out,
            &LatestCheckpoint {
                completed_steps: u64::from(trainer.completed_steps()),
                total_steps: meta.schedule.total_steps as u64,
                path: ".".into(),
                save_reason: reason,
            },
        )?;
    }
    Ok(())
}
