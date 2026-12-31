mod args;
mod observer;
mod paths;
mod preflight;
mod prime;
mod run;

use args::Args;
use rustymetal::dpo::RolloutSchedule;
use rustymetal::dpo::rl::{
    JsonlDaemonRewardProvider, peek_rl_checkpoint, prime::PrmInput, rollout_schedule,
};
use rustymetal::lora::checkpoint::{ERR_RL_OBJECTIVE_MISMATCH, ResumeExpectations, RlObjective};
use rustymetal::lora::telemetry::TelemetryCliConfig;
use rustymetal::lora::yield_ctl::YieldConfig;
use rustymetal::{Device, Error, Result};
use std::path::Path;

const CMD: &str = "rl-train";

pub(super) fn error(message: impl std::fmt::Display) -> Error {
    Error::InvalidArgument(format!("{CMD}: {message}"))
}

pub(crate) fn run(raw: Vec<String>) -> Result<i32> {
    let args = Args::parse(raw)?;
    if args.flag("--help") {
        println!("{}", super::HELP);
        return Ok(0);
    }
    args.check_adapter_flags()?;
    let resume = args.path("--resume");
    let fresh_prime = if resume.is_none() {
        prime::settings(&args, None)?
    } else {
        None
    };
    let preflight_only = args.flag("--preflight-only");
    let periodic = args.periodic()?;
    prime::validate_output_root(args.path(prime::PRM_ADAPTER), args.path("--out"))?;
    let output = args
        .path("--out")
        .map(|out| paths::ManagedOutputs::inspect(out, periodic.is_enabled()))
        .transpose()?;
    // Check checkpoint aliases before the shared reader's general symlink refusal.
    if let Some((out, dir)) = output.as_ref().zip(resume) {
        out.validate_resume(dir)?;
    }
    let state = resume
        .map(|path| peek_rl_checkpoint(path, true))
        .transpose()?;
    if args.flag("--raw") && state.as_ref().is_some_and(|state| !state.raw_mode) {
        return Err(error(ERR_RL_OBJECTIVE_MISMATCH));
    }
    let saved = state.as_ref().and_then(|state| state.rl_objective.as_ref());
    let mut config = args.objective(saved.map(RlObjective::config))?;
    let prime = if resume.is_some() {
        prime::settings(&args, saved)?
    } else {
        fresh_prime
    };
    let device = if args.flag("--cpu") {
        Device::Cpu
    } else {
        Device::Gpu
    };
    if let Some(saved) = saved {
        if saved.config() != &config {
            return Err(error(ERR_RL_OBJECTIVE_MISMATCH));
        }
        if config.schedule == RolloutSchedule::Fast
            && rollout_schedule(device, false).1 != config.fast_schedule_id
        {
            return Err(error(ERR_RL_OBJECTIVE_MISMATCH));
        }
    } else {
        (config.schedule, config.fast_schedule_id) =
            rollout_schedule(device, args.flag("--exact-rollouts"));
    }
    args.check_anchor(&config)?;
    let (reward_command, timeout) = args.reward()?;
    let argv_sha = reward_command.sha256();
    if saved.is_some_and(|saved| saved.argv_sha256() != argv_sha) {
        return Err(error(ERR_RL_OBJECTIVE_MISMATCH));
    }

    let (schedule, cap, ratio) =
        args.schedule(state.as_ref(), config.updates_per_cohort, periodic)?;
    if state
        .as_ref()
        .is_some_and(|saved| saved.completed_steps as usize == schedule.total_steps)
        && !preflight_only
    {
        return Err(error("--resume: already completed (use --init-adapter)"));
    }
    let min_hold = args.u64("--min-hold-secs")?;
    let yield_cfg = YieldConfig {
        yield_on_file: args.path("--yield-on-file").map(Path::to_owned),
        min_hold_secs: min_hold.unwrap_or(rustymetal::lora::yield_ctl::DEFAULT_MIN_HOLD_SECS),
        min_hold_secs_set: min_hold.is_some(),
    };
    yield_cfg.validate_cli(CMD)?;
    let telemetry = TelemetryCliConfig {
        telemetry_jsonl: if args.flag("--telemetry-jsonl") {
            Some(TelemetryCliConfig::parse_telemetry_path(
                CMD,
                args.value("--telemetry-jsonl").map(str::to_owned),
            )?)
        } else {
            None
        },
        ..TelemetryCliConfig::default()
    };
    telemetry.validate_flags(CMD, preflight_only, device == Device::Cpu)?;
    let model_path = args.model()?;
    let input_data = args.require_path("--data")?;
    let out = if preflight_only {
        args.path("--out")
    } else {
        Some(args.require_path("--out")?)
    };
    let mut reserved = vec![model_path, input_data];
    reserved.extend(out);
    reserved.extend(args.path("--resume"));
    reserved.extend(args.path("--init-adapter"));
    reserved.extend(yield_cfg.yield_on_file.as_deref());
    if let Some((dir, _, _)) = &prime {
        PrmInput::refuse_split_model(model_path)?;
        prime::validate_outputs(
            dir,
            out,
            periodic.is_enabled(),
            telemetry.telemetry_jsonl.as_deref(),
        )?;
    }
    telemetry.validate_paths(CMD, &reserved)?;
    if let Some(output) = output {
        output.validate_path("--data", input_data)?;
        if let Some(path) = yield_cfg.yield_on_file.as_deref() {
            output.validate_path("--yield-on-file", path)?;
        }
        if let Some(dir) = args.path("--init-adapter") {
            output.validate_init_adapter(dir)?;
        }
        output.validate_model(model_path)?;
    }

    let prm = prime
        .map(|(dir, beta, identity)| {
            PrmInput::open_with_model_check(dir, model_path, beta, identity, || {
                preflight::inspect_header(&args, model_path).map(|_| ())
            })
        })
        .transpose()?;
    if let Some((prm, saved)) = prm.as_ref().zip(state.as_ref()) {
        let (base, tokenizer) = prm.model_digests();
        ResumeExpectations::new(
            base.clone(),
            tokenizer.clone(),
            saved.dataset_sha256.clone(),
            saved.dataset_len,
        )
        .check_model_digests(saved)?;
    }
    if !preflight_only && let Some(dir) = resume {
        let verified = peek_rl_checkpoint(dir, false)?;
        if state
            .as_ref()
            .is_none_or(|state| state.checkpoint_id != verified.checkpoint_id)
        {
            return Err(error(ERR_RL_OBJECTIVE_MISMATCH));
        }
    }
    let mut lora = args.lora()?;
    let mut admit = || {
        preflight::admit(
            &args,
            model_path,
            &mut config,
            &mut lora,
            state.as_ref(),
            device,
            prm.as_ref(),
        )
    };
    let data = if let Some(prm) = &prm {
        prm.with_model_inputs(admit)?
    } else {
        admit()?
    };
    if preflight_only {
        return Ok(0);
    }
    let out = out.ok_or_else(|| error("--out is required"))?;
    let objective = RlObjective::new(config, argv_sha)?
        .with_prm(prm.as_ref().map(|input| input.identity().clone()));
    let judge = JsonlDaemonRewardProvider::new(reward_command, timeout)?;
    run::train(run::Invocation {
        args: &args,
        out,
        model_path,
        data,
        device,
        lora,
        state,
        objective,
        prm,
        judge,
        schedule,
        cap,
        ratio,
        periodic,
        telemetry,
        yield_cfg,
    })
}
