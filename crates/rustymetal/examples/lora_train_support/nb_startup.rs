//! Read-only NB-LoRA admission before the normal model-loading path.

use super::nb_outputs::BankOutputs;
use super::Args;
use super::nb_args::cli;
use super::setup::{parse_layers, planned_detached_gguf_weight_bytes, sac_offload_requested};
use rustymetal::finetune::export::check_patched_export_dirs;
use rustymetal::gguf::GgufHeaderPlan;
use rustymetal::lora::LoraConfig;
use rustymetal::lora::checkpoint::{
    NB_RESUME_BANK_REQUIRED, NB_RESUME_LEGACY, SavedTrainPlan, TrainerState, peek_trainer_state_metadata,
    read_nb_peft_headers, verify_nb_checkpoint,
};
use rustymetal::lora::null_basis::{NullBasisHeaders, NullBasisPlan, NullBasisSpec};
use rustymetal::lora::train_probe::headers::inspect_train_header;
use rustymetal::lora::train_probe::{
    detached_null_basis_need, resolve_detached_checkpoint_schedule,
};
use rustymetal::nn::LlamaModel;
use rustymetal::preflight::{self, Need};
use rustymetal::steer::bank::{BankSnapshot, GGUF_NOTE, HookPoint};
use rustymetal::{Device, Error, Result};
use std::path::Path;

pub(super) struct Prepared {
    pub basis: NullBasisSpec,
    pub state: Option<TrainerState>,
    w0: Option<String>,
    pub outputs: BankOutputs,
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
    let Some(bank_path) = args.nb.path.as_deref().map(Path::new) else {
        if resume
            .and_then(|dir| peek_trainer_state_metadata(dir).ok())
            .is_some_and(|state| state.nb_lora.is_some())
        {
            return Err(cli(NB_RESUME_BANK_REQUIRED));
        }
        return Ok(Startup::Ordinary);
    };
    let state = resume
        .map(peek_trainer_state_metadata)
        .transpose()
        .map_err(checkpoint_error)?;
    if state.as_ref().is_some_and(|state| state.nb_lora.is_none()) {
        return Err(cli(NB_RESUME_LEGACY));
    }
    let path = Path::new(&args.model_path);
    let gguf = path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
    if args.save_merged.is_some() && (gguf || !path.is_dir()) {
        return Err(cli(
            "--save-merged requires a dense safetensors model directory",
        ));
    }
    super::precheck_header_flags(args, path, gguf)?;
    let gguf_plan = gguf
        .then(|| GgufHeaderPlan::read(path, &args.offload))
        .transpose()
        .map_err(boundary)?;
    let headers = match &gguf_plan {
        Some(plan) => NullBasisHeaders::from_gguf(plan),
        None => NullBasisHeaders::from_hf(path),
    }
    .map_err(boundary)?;
    if let Some(merged_dir) = args.save_merged.as_deref() {
        if !headers.dense_safetensors {
            return Err(cli(
                "--save-merged requires a dense safetensors model directory",
            ));
        }
        check_patched_export_dirs(path, Path::new(merged_dir)).map_err(boundary)?;
    }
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
    let outputs = BankOutputs::new(args, bank_path, bank.file_id())?;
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
    Ok(Startup::Prepared(Box::new(Prepared {
        basis,
        state,
        w0,
        outputs,
    })))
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
                args.cpu,
                args.preflight_only,
                args.skip_preflight,
                args.data.is_some(),
                args.batch_opt,
                args.accum_opt,
                args.checkpoint_every,
                args.grad_checkpoint,
            )
            .map_err(checkpoint_error)?;
    }
    let saved_plan = state.and_then(|st| st.train_plan.as_ref());
    let sac_active = args.train_plan_cli.sac || matches!(saved_plan, Some(SavedTrainPlan::Sac));
    let offload_active = if sac_active {
        sac_offload_requested(&args.offload)
    } else {
        !args.offload.is_default()
    };
    let topo = args.train_plan_cli.precheck_model_and_init_adapter(
        "lora-train",
        false,
        path,
        offload_active,
        None,
        saved_plan,
    )?;
    let topo = match topo {
        Some(topo) => topo,
        None => inspect_train_header(path, offload_active)?,
    };
    let schedule = match saved_plan {
        Some(saved) => saved.to_schedule(),
        None => resolve_detached_checkpoint_schedule(
            args.train_plan_cli.sac,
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
    let base_bytes = if !sac_active && args.offload.is_default() && gguf.is_some() {
        Some(preflight::estimate_weight_bytes(path)?.saturating_mul(preflight::weight_multiplier()))
    } else {
        planned_detached_gguf_weight_bytes(gguf, device, &args.offload, sac_active)?
    };
    let need = detached_null_basis_need(
        path,
        device,
        base_bytes,
        offload_active,
        plan,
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
