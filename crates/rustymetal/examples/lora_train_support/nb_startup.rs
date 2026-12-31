//! Read-only NB-LoRA admission before the normal model-loading path.

use super::{Args, nb_args::cli, setup::parse_layers};
use rustymetal::gguf::GgufHeaderPlan;
use rustymetal::lora::checkpoint::{
    NB_RESUME_BANK_REQUIRED, NB_RESUME_LEGACY, TrainerState, peek_trainer_state_metadata,
    read_nb_peft_headers, verify_nb_checkpoint,
};
use rustymetal::lora::null_basis::{NullBasisHeaders, NullBasisPlan, NullBasisSpec};
use rustymetal::lora::telemetry::{paths_overlap, validate_diagnostic_paths};
use rustymetal::lora::train_probe::headers::inspect_train_header;
use rustymetal::lora::train_probe::{
    detached_null_basis_need, resolve_detached_checkpoint_schedule,
};
use rustymetal::lora::{EmaMemoryFootprint, LoraConfig};
use rustymetal::nn::LlamaModel;
use rustymetal::preflight::{self, Need};
use rustymetal::steer::bank::{BankSnapshot, GGUF_NOTE, HookPoint};
use rustymetal::{Device, Error, Result};
use std::path::Path;

pub(super) struct Prepared {
    pub basis: NullBasisSpec,
    pub state: Option<TrainerState>,
    w0: Option<String>,
}

impl Prepared {
    pub fn check_loaded(&self, model: &LlamaModel, config: &LoraConfig) -> Result<()> {
        if let Some(expected) = &self.w0
            && !model
                .w0_identity()
                .is_some_and(|w0| &w0.w0_sha256 == expected)
        {
            return Err(cli(
                "invalid --null-basis bank: subspace bank: W0Identity mismatch",
            ));
        }
        self.basis
            .plan()
            .check_model_targets(model, config)
            .map_err(boundary)?;
        if self.w0.is_none() {
            eprintln!("{GGUF_NOTE}");
        }
        Ok(())
    }
}

pub(super) enum Startup {
    Ordinary,
    PreflightDone,
    Prepared(Box<Prepared>),
}

pub(super) fn prepare(args: &Args) -> Result<Startup> {
    let resume = args.resume.as_deref().map(Path::new);
    let state = resume
        .map(peek_trainer_state_metadata)
        .transpose()
        .map_err(|e| {
            if args.nb.path.is_some()
                || matches!(&e, Error::Format(s) if s.starts_with("invalid NB-LoRA checkpoint"))
            {
                checkpoint_error(e)
            } else {
                e
            }
        })?;
    let bank_path = match (
        args.nb.path.as_deref(),
        state.as_ref().map(|s| s.nb_lora.is_some()),
    ) {
        (None, Some(true)) => return Err(cli(NB_RESUME_BANK_REQUIRED)),
        (Some(_), Some(false)) => return Err(cli(NB_RESUME_LEGACY)),
        (None, _) => return Ok(Startup::Ordinary),
        (Some(bank), _) => Path::new(bank),
    };
    reject_alias(args, bank_path)?;
    let path = Path::new(&args.model_path);
    let gguf = path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
    if args.save_merged.is_some() && (gguf || !path.is_dir()) {
        return Err(cli(
            "--save-merged requires a dense safetensors model directory",
        ));
    }
    let gguf_plan = gguf
        .then(|| GgufHeaderPlan::read(path, &args.offload))
        .transpose()
        .map_err(boundary)?;
    let headers = match &gguf_plan {
        Some(plan) => NullBasisHeaders::from_gguf(plan),
        None => NullBasisHeaders::from_hf(path),
    }
    .map_err(boundary)?;
    let w0 = if gguf {
        None
    } else {
        Some(
            rustymetal::wsp::W0Identity::from_safetensors_dir_header_only(path)
                .map_err(boundary)?
                .w0_sha256,
        )
    };
    let bank = BankSnapshot::open(
        bank_path,
        w0.as_deref(),
        headers.config.hidden_size,
        headers.config.num_layers,
    )
    .map_err(|e| cli(format_args!("invalid --null-basis bank: {}", reason(&e))))?;
    if bank.hook() != HookPoint::TrunkLayers {
        return Err(cli("subspace bank hook_point must be trunk_layers"));
    }
    let id = bank.resolve_id(args.nb.id).map_err(boundary)?;
    reject_hardlink_alias(args, bank_path)?;
    let (config, folded) = if let (Some(dir), Some(st)) = (resume, &state) {
        let (config, tensors) = read_nb_peft_headers(dir, st).map_err(checkpoint_error)?;
        (config, Some(tensors))
    } else {
        (fresh_config(args, headers.config.num_layers)?, None)
    };
    let plan = NullBasisPlan::from_headers(
        &headers,
        &config,
        &bank,
        id,
        args.nb.mode.unwrap_or_default(),
    )
    .map_err(boundary)?;
    let check_folded = |plan: &NullBasisPlan| -> Result<()> {
        if let (Some(tensors), Some(st)) = (&folded, &state) {
            headers
                .check_folded_headers(plan, &config, tensors, st)
                .map_err(checkpoint_error)?;
        }
        Ok(())
    };
    if args.save_merged.is_some() && !headers.dense_safetensors {
        return Err(cli(
            "--save-merged requires a dense safetensors model directory",
        ));
    }
    if args.preflight_only
        && let (Some(dir), Some(st)) = (resume, &state)
    {
        verify_nb_checkpoint(dir, st, None).map_err(checkpoint_error)?;
    }
    admit(
        args,
        &plan,
        bank.byte_len(),
        state.as_ref(),
        gguf_plan.as_ref(),
    )?;
    if args.preflight_only {
        check_folded(&plan)?;
        return Ok(Startup::PreflightDone);
    }
    let basis = NullBasisSpec::derive(plan, &bank, id).map_err(boundary)?;
    if let (Some(dir), Some(st)) = (resume, &state) {
        verify_nb_checkpoint(dir, st, Some(&basis)).map_err(|e| match &e {
            Error::InvalidArgument(s) if s.starts_with("NB-LoRA basis mismatch") => boundary(e),
            _ => checkpoint_error(e),
        })?;
    }
    check_folded(basis.plan())?;
    Ok(Startup::Prepared(Box::new(Prepared { basis, state, w0 })))
}

pub(super) fn fresh_config(args: &Args, layers: usize) -> Result<LoraConfig> {
    let mut config = args.cfg.clone();
    config.target_modules =
        LoraConfig::parse_targets(args.targets_spec.as_deref().unwrap_or_default())
            .map_err(boundary)?;
    config.layers_to_transform = args
        .layers_spec
        .as_deref()
        .map(|spec| parse_layers(spec, layers))
        .transpose()
        .map_err(cli)?;
    Ok(config)
}

fn admit(
    args: &Args,
    plan: &NullBasisPlan,
    bank_bytes: usize,
    state: Option<&TrainerState>,
    gguf: Option<&GgufHeaderPlan>,
) -> Result<()> {
    let path = Path::new(&args.model_path);
    let interval =
        super::resolve_checkpoint_every(args.checkpoint_every, args.grad_checkpoint, args.low_mem);
    if let Some(dir) = args.resume.as_deref() {
        args.train_plan_cli
            .precheck_resume_state(
                "lora-train",
                false,
                Path::new(dir),
                true,
                args.data.is_some(),
                args.batch_opt,
                args.accum_opt,
                args.checkpoint_every,
                args.grad_checkpoint,
            )
            .map_err(checkpoint_error)?;
    }
    let topo = inspect_train_header(path, !args.offload.is_default())?;
    let schedule = match state.and_then(|st| st.train_plan.as_ref()) {
        Some(saved) => saved.to_schedule(),
        None => resolve_detached_checkpoint_schedule(
            args.train_plan_cli.checkpoint_layers,
            interval,
            Some(&topo),
        )?,
    };
    let raw = args.raw_mode || state.is_some_and(|st| st.raw_mode);
    let no_eos = args.no_append_eos || state.is_some_and(|st| st.no_append_eos);
    let batch = state.map_or(args.batch_opt.unwrap_or(1), |st| st.batch);
    let width = super::estimate_detached_width_lora(path, args.data.as_deref(), raw, no_eos)?;
    let device = if args.cpu { Device::Cpu } else { Device::Gpu };
    let facts = if args.cpu || args.preflight_only {
        preflight::probe_cpu()
    } else {
        preflight::probe()
    };
    let base_bytes = gguf
        .map(|plan| {
            if args.offload.is_default() {
                return preflight::estimate_weight_bytes(path)
                    .map(|n| n.saturating_mul(preflight::weight_multiplier()));
            }
            let placement =
                plan.placement(device, Default::default(), &args.offload, None, None)?;
            Ok(preflight::planned_gguf_training_weight_bytes(
                plan, &placement,
            ))
        })
        .transpose()?;
    let ema = if let Some(st) = state {
        st.ema
            .as_ref()
            .map(|_| EmaMemoryFootprint::from_manifest(&st.params, st.peft_experts))
    } else {
        args.ema_cli.decay_bits.map(|_| plan.ema_footprint())
    };
    let need = detached_null_basis_need(
        path,
        device,
        base_bytes,
        !args.offload.is_default(),
        plan,
        ema,
        &schedule,
        batch,
        width,
        &facts,
    )?;
    let host = Need {
        base_weight_bytes: 0,
        activation_bytes: plan.host_peak_bytes(bank_bytes),
        trainable_state_bytes: 0,
        pool_bytes: need.pool_bytes,
    };
    if args.preflight_only {
        let limit = if host.total() > need.total() {
            &host
        } else {
            &need
        };
        preflight::run_with_facts(limit, &facts, args.skip_preflight, true)?;
    } else {
        preflight::run_with_facts(&host, &facts, args.skip_preflight, false)?;
        preflight::run_with_facts(&need, &facts, args.skip_preflight, false)?;
    }
    Ok(())
}

fn reject_alias(args: &Args, bank: &Path) -> Result<()> {
    let out = (!args.out.is_empty()).then(|| Path::new(&args.out));
    let roots = [out, args.save_merged.as_deref().map(Path::new)];
    let direct = [
        args.telemetry_cfg.telemetry_jsonl.as_deref(),
        args.telemetry_cfg.trace_kernels.as_deref(),
        args.loop_depth_cfg.eval_jsonl.as_deref().map(Path::new),
        args.yield_cfg.yield_on_file.as_deref(),
    ];
    if roots
        .into_iter()
        .chain(direct)
        .flatten()
        .any(|p| paths_overlap(bank, p).unwrap_or(true))
    {
        return Err(cli(
            "--null-basis bank aliases a training or merged output file",
        ));
    }
    Ok(())
}

fn reject_hardlink_alias(args: &Args, bank: &Path) -> Result<()> {
    let bank = rustymetal::lora::telemetry::normalize_resolved_path(bank).map_err(boundary)?;
    let out = (!args.out.is_empty()).then(|| Path::new(&args.out));
    let roots: Vec<_> = [out, args.save_merged.as_deref().map(Path::new)]
        .into_iter()
        .flatten()
        .collect();
    if validate_diagnostic_paths("lora-train", Some(&bank), None, &roots).is_err() {
        return Err(cli(
            "--null-basis bank aliases a training or merged output file",
        ));
    }
    Ok(())
}

fn reason(e: &Error) -> &str {
    match e {
        Error::InvalidArgument(s) | Error::Format(s) | Error::Unsupported(s) | Error::Io(s) => s,
        _ => "could not validate input",
    }
}

fn boundary(e: Error) -> Error {
    let msg = reason(&e);
    if msg.starts_with("lora-train:") {
        e
    } else {
        cli(msg)
    }
}

pub(super) fn checkpoint_error(e: Error) -> Error {
    let msg = reason(&e);
    if msg.starts_with("lora-train:") {
        e
    } else if msg.starts_with("invalid NB-LoRA checkpoint:") {
        cli(msg)
    } else {
        cli(format_args!("invalid NB-LoRA checkpoint: {msg}"))
    }
}
